"""Bucketed nested summon for slow-sync LoRA collection (no-merge default).

Problem: stock ``layered_summon_lora_params`` (verl, baked into the image)
enters one ``FSDP.summon_full_params`` context per decoder layer (~48) plus
one per separately-wrapped LoRA submodule (up to hundreds for MoE experts).
Each context all-gathers the FULL submodule weights (base + LoRA) to keep a
few MB of LoRA: ~70GB moved per step for ~0.6GB of adapters (~5s/step).

This patch reorganizes the SAME stock calls without changing semantics:

1. Bucketed nested summon: enter N layer contexts together (default 4),
   extract all LoRA, single CUDA sync + single ``empty_cache`` per bucket.
   Same all-gather volume, far fewer round-trips/syncs. Peak memory stays
   bounded (bucket * layer size).
2. Adaptive expert-phase skip: on the first call, run every phase and record
   which keys each phase contributes. If the per-submodule (expert/head)
   loop contributes zero NEW keys (layer summons already covered them via
   ``recurse=True``), skip that whole loop on later steps.
3. Self-validating: every step compares the collected key set against the
   baseline; every ``GRPO_SUMMON_VALIDATE_EVERY`` steps (default 25) runs the
   stock implementation once and compares keys AND values. Any divergence
   permanently restores the stock implementation (fail-safe).

Only the CPU-materialization path (slow sync) is optimized;
``preserve_tensor_device=True`` (fast sync) delegates to stock untouched.

Env knobs (all optional):
  GRPO_BUCKETED_SUMMON=0          disable (default 1)
  GRPO_SUMMON_BUCKET_LAYERS=4     layers per nested bucket
  GRPO_SUMMON_BUCKET_EXPERTS=8    expert/head submodules per bucket
  GRPO_SUMMON_VALIDATE_EVERY=25   full stock revalidation interval (0=off)

Live via the repo mount (no image rebuild); installed from
``patches.apply.apply_all_patches`` which runs in every Ray worker.
"""

from __future__ import annotations

import logging
import os
import re
from collections import OrderedDict
from contextlib import ExitStack

logger = logging.getLogger(__name__)

_INSTALLED = False
_ORIG = {}  # module-attr -> original function
_STATE = {}  # id(fsdp_module) -> per-module adaptive state


def _enabled() -> bool:
    return os.environ.get("GRPO_BUCKETED_SUMMON", "1").lower().strip() not in (
        "0",
        "false",
        "no",
    )


def _int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, str(default))))
    except Exception:
        return default


def _normalize_lora_name(name: str) -> str:
    name = name.replace("_fsdp_wrapped_module.", "")
    name = name.replace("._fsdp_wrapped_module", "")
    return re.sub(r"\.default(?=\.weight$|$)", "", name)


def _sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _extract_layer_submodule(submodule, peft_model, prefix):
    """Mirror of stock per-submodule extraction (PEFT filter + supplement)."""
    from peft.utils.save_and_load import get_peft_model_state_dict

    submodule_state = submodule.state_dict()
    sub_lora_params = get_peft_model_state_dict(peft_model, state_dict=submodule_state)
    for state_name, state_value in submodule_state.items():
        if "lora_" not in state_name and "lora_embedding_" not in state_name:
            continue
        normalized_name = _normalize_lora_name(state_name)
        sub_lora_params.setdefault(normalized_name, state_value)
    submodule._is_root = False
    out = OrderedDict()
    for name, param in sub_lora_params.items():
        value = param.full_tensor() if hasattr(param, "full_tensor") else param
        out[f"{prefix}.{name}"] = value.detach()
    return out


def _to_cpu_nb(value):
    try:
        import torch

        if isinstance(value, torch.Tensor) and value.is_cuda:
            return value.to("cpu", non_blocking=True)
    except Exception:
        pass
    try:
        return value.cpu()
    except Exception:
        return value


def _find_ancestor(module_name, layer_targets):
    """Return the layer-target orig name that is an ancestor of module_name.

    layer_targets entries are (orig, fixed, submodule) 3-tuples.
    """
    for orig, _, _ in layer_targets:
        if module_name == orig or module_name.startswith(orig + "."):
            return orig
    return None


def _bucketed_layered_summon(fsdp_module, preserve_tensor_device: bool = False):
    import verl.utils.fsdp_utils as fsdp_utils
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from verl.utils.device import get_torch_device

    from grpo_library.patches.bucketed_summon import _ORIG as _orig_ref

    orig_fn = _orig_ref.get("stock")
    if preserve_tensor_device or orig_fn is None or _ORIG.get("restored"):
        return orig_fn(fsdp_module, preserve_tensor_device=preserve_tensor_device)
    try:
        return _bucketed_layered_summon_inner(fsdp_module)
    except Exception as exc:
        logger.error("bucketed_summon: exception %r, restoring stock", exc)
        _restore_stock()
        return orig_fn(fsdp_module, preserve_tensor_device=False)


def _bucketed_layered_summon_inner(fsdp_module):
    import verl.utils.fsdp_utils as fsdp_utils
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from verl.utils.device import get_torch_device

    from grpo_library.patches.bucketed_summon import _ORIG as _orig_ref

    orig_fn = _orig_ref.get("stock")
    assert orig_fn is not None
    from peft.utils.save_and_load import get_peft_model_state_dict

    layer_bucket = _int_env("GRPO_SUMMON_BUCKET_LAYERS", 4)
    expert_bucket = _int_env("GRPO_SUMMON_BUCKET_EXPERTS", 8)
    validate_every = _int_env("GRPO_SUMMON_VALIDATE_EVERY", 25)

    prefix_list = [
        "_fsdp_wrapped_module.base_model.model.",
        "_fsdp_wrapped_module.base_model.model.model.",
        "_fsdp_wrapped_module.base_model.model.model.layers.",
        "_fsdp_wrapped_module.base_model.model.model.language_model.layers.",
        "base_model.model.",
        "base_model.model.model.",
        "base_model.model.model.layers.",
        "base_model.model.model.language_model.layers.",
    ]
    peft_model = getattr(fsdp_module, "_fsdp_wrapped_module", fsdp_module)

    def _prefix_submodules(module, prefix):
        for name, submodule in module.named_modules():
            if name.startswith(prefix) and "." not in name[len(prefix) :]:
                yield name, submodule

    layer_targets = []
    for prefix in prefix_list:
        for name, submodule in _prefix_submodules(fsdp_module, prefix):
            fixed = name.replace("_fsdp_wrapped_module.base_model.model.", "base_model.model.")
            if name.endswith(".model") or name.endswith(".layers"):
                continue
            if fsdp_utils.fsdp_version(submodule) > 0:
                layer_targets.append((name, fixed, submodule))

    # Map each LoRA-submodule to its ancestor layer target (by module path).
    # A layer summon with recurse=True gathers all descendant FSDP units, so
    # their state dicts can be read with NO extra collective while the layer
    # context is active. Only submodules with no summoned ancestor (e.g. a
    # root-wrapped lm_head) still need an individual summon.
    def _collect_expert_targets():
        targets = []
        for module_name, submodule in fsdp_module.named_modules():
            if (
                ".lora_A." not in module_name
                and ".lora_B." not in module_name
                and ".lora_embedding_A." not in module_name
                and ".lora_embedding_B." not in module_name
            ):
                continue
            if fsdp_utils.fsdp_version(submodule) <= 0:
                continue
            targets.append((module_name, submodule))
        return targets

    expert_targets = _collect_expert_targets()
    layer_names = [orig for orig, _, _ in layer_targets]
    covered: dict[int, list] = {}
    uncovered = []
    for module_name, submodule in expert_targets:
        ancestor = _find_ancestor(module_name, layer_targets)
        if ancestor is None:
            uncovered.append((module_name, submodule))
        else:
            covered.setdefault(ancestor, []).append((module_name, submodule))
    if covered:
        print(
            f"[bucketed_summon] {sum(len(v) for v in covered.values())} submodules "
            f"covered by layer summons, {len(uncovered)} need individual summon",
            flush=True,
        )

    def _extract_expert_nosummon(module_name, submodule, lora_params):
        added = 0
        for state_name, state_value in submodule.state_dict().items():
            normalized_name = _normalize_lora_name(f"{module_name}.{state_name}")
            value = (
                state_value.full_tensor() if hasattr(state_value, "full_tensor") else state_value
            )
            if normalized_name not in lora_params:
                added += 1
            lora_params[normalized_name] = _to_cpu_nb(value)
        submodule._is_root = False
        return added

    def _run_layer_buckets():
        params = OrderedDict()
        for i in range(0, len(layer_targets), layer_bucket):
            chunk = layer_targets[i : i + layer_bucket]
            pending = []
            with ExitStack() as stack:
                for _orig, fixed, submodule in chunk:
                    stack.enter_context(FSDP.summon_full_params(submodule, writeback=False))
                    pending.append((_orig, fixed, submodule))
                for _orig, fixed, submodule in pending:
                    for key, value in _extract_layer_submodule(
                        submodule, peft_model, fixed
                    ).items():
                        params[key] = _to_cpu_nb(value)
                    for module_name, expert_sub in covered.get(_orig, []):
                        _extract_expert_nosummon(module_name, expert_sub, params)
                _sync()
        return params

    def _run_expert_buckets(lora_params):
        added = 0
        for i in range(0, len(uncovered), expert_bucket):
            chunk = uncovered[i : i + expert_bucket]
            pending = []
            with ExitStack() as stack:
                for module_name, submodule in chunk:
                    stack.enter_context(FSDP.summon_full_params(submodule, writeback=False))
                    pending.append((module_name, submodule))
                for module_name, submodule in pending:
                    for state_name, state_value in submodule.state_dict().items():
                        normalized_name = _normalize_lora_name(f"{module_name}.{state_name}")
                        value = (
                            state_value.full_tensor()
                            if hasattr(state_value, "full_tensor")
                            else state_value
                        )
                        if normalized_name not in lora_params:
                            added += 1
                        lora_params[normalized_name] = _to_cpu_nb(value)
                    submodule._is_root = False
                _sync()
        return added

    def _run_root_phase(lora_params):
        if fsdp_utils.fsdp_version(fsdp_module) > 0:
            with FSDP.summon_full_params(fsdp_module, recurse=False, writeback=False):
                for name, param in peft_model.named_parameters():
                    is_root_adapter = ("lora_" in name or "lora_embedding_" in name) and (
                        ".embed_tokens." in name
                        or name.startswith("base_model.model.model.embed_tokens.")
                        or ".visual.pos_embed." in name
                        or (
                            (".lm_head." in name or name.startswith("base_model.model.lm_head."))
                            and "._fsdp_wrapped_module." not in name
                        )
                    )
                    if not is_root_adapter:
                        continue
                    normalized_name = _normalize_lora_name(name)
                    value = param.full_tensor() if hasattr(param, "full_tensor") else param
                    lora_params[normalized_name] = _to_cpu_nb(value.detach())
            _sync()

    def _full_stock():
        lora_params = OrderedDict()
        lora_params.update(_run_layer_buckets())
        _run_expert_buckets(lora_params)
        _run_root_phase(lora_params)
        try:
            get_torch_device().empty_cache()
        except Exception:
            pass
        return lora_params

    if expert_bucket <= 0:
        expert_bucket = 8
    mod_id = id(fsdp_module)
    state = _STATE.get(mod_id)
    if state is None:
        state = {"calls": 0, "baseline": None, "skip_expert": False}
        _STATE[mod_id] = state
    state["calls"] += 1

    if state["baseline"] is None:
        lora_params = OrderedDict()
        lora_params.update(_run_layer_buckets())
        added = _run_expert_buckets(lora_params)
        _run_root_phase(lora_params)
        try:
            get_torch_device().empty_cache()
        except Exception:
            pass
        if added == 0:
            state["skip_expert"] = True
            print(
                f"[bucketed_summon] expert loop redundant ({len(lora_params)} keys), skipping",
                flush=True,
            )
        else:
            print(
                f"[bucketed_summon] expert loop adds {added} unique keys, keeping",
                flush=True,
            )
        state["baseline"] = frozenset(lora_params.keys())
        return lora_params

    if validate_every > 0 and state["calls"] % validate_every == 0:
        stock = orig_fn(fsdp_module, preserve_tensor_device=False)
        fast = _full_stock()
        ok = set(stock.keys()) == set(fast.keys()) and all(
            _tensors_equal(stock[k], fast[k]) for k in stock.keys()
        )
        if not ok:
            logger.error("bucketed_summon: validation diverged, restoring stock")
            _restore_stock()
            return stock
        print(f"[bucketed_summon] periodic validation passed ({len(fast)} tensors)", flush=True)
        state["baseline"] = frozenset(fast.keys())
        return fast

    lora_params = OrderedDict()
    lora_params.update(_run_layer_buckets())
    if not state["skip_expert"]:
        _run_expert_buckets(lora_params)
    _run_root_phase(lora_params)
    try:
        get_torch_device().empty_cache()
    except Exception:
        pass
    if set(lora_params.keys()) != set(state["baseline"]):
        logger.warning("bucketed_summon: key set changed, running stock once")
        stock = orig_fn(fsdp_module, preserve_tensor_device=False)
        state["baseline"] = frozenset(stock.keys())
        state["skip_expert"] = False
        return stock
    return lora_params


def _tensors_equal(a, b) -> bool:
    try:
        import torch

        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            if a.shape != b.shape or a.dtype != b.dtype:
                return False
            return bool(torch.equal(a.cpu(), b.cpu()))
        return True
    except Exception:
        return False


def _restore_stock() -> None:
    # Delegate to stock from now on. The module attribute is left in place so outer
    # wrappers installed later (layered_lora_complete, slow_sync coalescing) stay active.
    _ORIG["restored"] = True


def apply_bucketed_summon_patch() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    if not _enabled():
        return
    try:
        import verl.utils.fsdp_utils as fsdp_utils
    except Exception as exc:
        logger.warning("bucketed_summon: skipped (no verl): %s", exc)
        return
    outer = getattr(fsdp_utils, "layered_summon_lora_params", None)
    # layered_lora_complete must stay outermost: replace what it wraps, then re-wrap.
    orig = getattr(outer, "_grpo_layered_complete_inner", outer)
    if orig is None or getattr(orig, "_grpo_bucketed", False):
        return
    _ORIG["stock"] = orig
    _ORIG["fsdp_utils"] = orig
    fsdp_utils.layered_summon_lora_params = _bucketed_layered_summon
    _bucketed_layered_summon._grpo_bucketed = True  # type: ignore[attr-defined]
    try:
        import verl.workers.fsdp_workers as fsdp_workers

        if getattr(fsdp_workers, "layered_summon_lora_params", None) in (orig, outer):
            _ORIG["fsdp_workers"] = orig
            fsdp_workers.layered_summon_lora_params = _bucketed_layered_summon
    except Exception:
        pass
    from grpo_library.patches.layered_lora_complete import install_layered_lora_complete

    install_layered_lora_complete()
    _INSTALLED = True
    print(
        f"[bucketed_summon] installed (layers={_int_env('GRPO_SUMMON_BUCKET_LAYERS', 4)} experts={_int_env('GRPO_SUMMON_BUCKET_EXPERTS', 8)})",
        flush=True,
    )
