"""Gather only the LoRA shards for the adapter-only (no-merge) FSDP1 LoRA sync.

verl's ``collect_lora_params(layered_summon=False, base_sync_done=True)`` does
``FSDP.summon_full_params(root, writeback=False)`` and then reads the adapter via
``get_peft_model_state_dict``. That all-gathers the *whole* model on every rank
(Qwen3-8B: ~16 GiB bf16 per rank, ~3.8 s/step) to read ~195 MiB of LoRA factors.
Inside the summon, ``state_dict()`` also re-chunks every separately wrapped LoRA
unit into a DTensor (SHARDED_STATE_DICT + device_mesh) which ``full_tensor()`` then
all-gathers again, one collective per tensor.

Fix: read the LoRA parameters straight from the FSDP1 flat-parameter shards.
For every FSDP unit (``handle.flat_param``) and every original parameter whose
clean FQN contains ``lora_`` (``lora_A/B`` Linear units, ``lora_embedding_A/B``
ParameterDicts that live in the root unit, parent-owned ParamWrapper factors in
decoder-layer units), each rank holds a contiguous 1-D piece
``flat_param[offset_in_shard : offset_in_shard + numel_in_shard]`` (possibly
empty). Pieces are concatenated as raw bytes into one buffer per process group,
exchanged with ONE ``all_gather_into_tensor`` (per-rank piece lengths are
all-gathered once and cached), reassembled in rank order (shards are contiguous
and rank-ordered, so this is the exact unsharded parameter), copied to the CPU
in one D2H transfer and handed to ``get_peft_model_state_dict(peft_model,
state_dict=..., save_embedding_layers=False)`` so key names and filtering are
PEFT's own. Base weights are never gathered; peak extra GPU memory is ~2x the
adapter size. Returned CPU tensors are views into one contiguous CPU buffer.

Same contract as the stock path: dict name -> full unsharded tensor on CPU,
names exactly as ``get_peft_model_state_dict(peft_model, save_embedding_layers=False)``
(i.e. what ``patches/lora_payload.py`` makes stock return). The frozen base
``embed_tokens`` / ``lm_head`` are never included, so if the lora_payload filter
is disabled (``GRPO_LORA_SYNC_BASE_EMBED=1``) this delegates to stock.

``layered_summon=True`` (MoE/VL configs; stock = verl ``layered_summon_lora_params``,
possibly grpo's ``bucketed_summon`` replacement, which per-layer/per-unit summons ~70 GB
per step) uses the same shard gather. Layered stock emits a *subset / reordering* of the
full adapter dict (layers first, then separately wrapped head/vision units, then root
embeddings; raw verl stock silently omits LoRA it cannot see by name, e.g. Gemma4
``embed_tokens_per_layer`` -- fixed by ``patches/layered_lora_complete.py``), with two
``.default``-stripping spellings. So the first layered call runs stock (under
``save_embedding_layers=False``), checks that every stock key exists in the gathered
candidates (both spellings) with ``torch.equal`` values on all ranks, and records stock's
exact key list PLUS (appended) the PEFT names of any gathered LoRA tensor stock still
omitted; later calls return the gathered tensors under that list (identical keys, order,
dtypes, CPU). Mismatch disables only the layered fast
path. ``GRPO_LORA_FAST_COLLECT_LAYERED=0`` disables it (default 1); periodic
revalidation (``GRPO_LORA_FAST_COLLECT_VALIDATE=N``) also re-checks the key list.
``GRPO_LORA_FAST_COLLECT_VALIDATE=-1`` does not skip the layered learning call.

``preserve_tensor_device=True`` (opt-in fast CUDA-IPC sync, ``lora.sync_mode: fast``): stock
ignores ``layered_summon`` there and always runs ``layered_summon_lora_params(preserve_tensor_device=True)``
(GPU clones, ~9.7 s on Gemma4-26B vs ~1.2 s for the shard gather). The same layered logic runs with
the reassembled buffer kept on the GPU (one allocation, returned tensors are views into it) and
its own learned key list / first-call validation against that stock preserve path. The buffer is
allocated from non-expandable segments so it can be CUDA-IPC shared without ``pidfd_getfd``
(i.e. without ``docker --cap-add SYS_PTRACE``), like the slow path's post-``set_expandable_segments(False)``
H2D copies. ``GRPO_LORA_FAST_COLLECT_PRESERVE=0`` delegates it to stock again.

Delegates to the wrapped function (stock or an earlier wrapper) for anything
else: FSDP2 / no FSDP, ``base_sync_done=False``,
non-LoRA / ``bias != "none"`` / ``modules_to_save`` / trainable-token adapters,
``NO_SHARD`` or currently-unsharded handles (called inside forward/summon),
shared (tied) LoRA params, CPU shards on an NCCL group, no LoRA params found.

Self-validating: the first fast call (all ranks) also runs the wrapped stock
function (with ``save_embedding_layers=False``) and compares key sets and
``torch.equal`` per tensor; any mismatch on any rank permanently falls back to
stock. ``GRPO_LORA_FAST_COLLECT_VALIDATE=N`` revalidates every N calls
(default 0 = first call only; ``-1`` never validates).

Env: ``GRPO_LORA_FAST_COLLECT=0`` disables (default 1).
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import re
from collections import OrderedDict
from typing import Any

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_ALIGN = 16  # byte alignment of each tensor inside the assembled buffer
_PLAN_ATTR = "_grpo_lora_fast_collect_plan"
_STATE: dict = {
    "disabled": False,
    "calls": 0,
    "logged": False,
    "disabled_layered": False,
    "layered_calls": 0,
    "layered_keys": {},  # id(root FSDP) -> key order learned from layered stock
    "logged_layered": False,
    "disabled_preserve": False,
    "preserve_calls": 0,
    "logged_preserve": False,
}


def _enabled() -> bool:
    return os.environ.get("GRPO_LORA_FAST_COLLECT", "1").strip().lower() not in ("0", "false", "no")


def _layered_enabled() -> bool:
    return os.environ.get("GRPO_LORA_FAST_COLLECT_LAYERED", "1").strip().lower() not in (
        "0",
        "false",
        "no",
    )


def _preserve_enabled() -> bool:
    return os.environ.get("GRPO_LORA_FAST_COLLECT_PRESERVE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
    )


def _env_expandable_segments() -> bool:
    """Process-default ``expandable_segments`` (what the allocator starts with)."""
    for var in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        m = re.search(r"expandable_segments:\s*(\w+)", os.environ.get(var, ""))
        if m:
            return m.group(1).strip().lower() == "true"
    return False


@contextlib.contextmanager
def non_expandable_segments(restore: bool | None = None):
    """CUDA allocations inside come from non-expandable segments (CUDA-IPC shareable via
    ``cudaIpcGetMemHandle``; expandable-segment memory needs ``pidfd_getfd`` = SYS_PTRACE).

    The caching allocator skips cached expandable blocks while the setting is off, so this
    also holds when free expandable memory is cached. verl's rollout_mode does the same
    (``set_expandable_segments(False)``) before the slow path's H2D copies. There is no
    getter for the current value: ``restore`` (None = leave it off) is set on exit.
    """
    setter = getattr(torch.cuda.memory, "_set_allocator_settings", None)
    if setter is None or not torch.cuda.is_available():
        yield
        return
    setter("expandable_segments:False")
    try:
        yield
    finally:
        if restore is not None:
            setter(f"expandable_segments:{bool(restore)}")


def _validate_every() -> int:
    try:
        return int(os.environ.get("GRPO_LORA_FAST_COLLECT_VALIDATE", "0"))
    except ValueError:
        return 0


def _base_embed_filter_on() -> bool:
    # Mirrors patches/lora_payload.py: stock returns base embed/lm_head unless this is 0.
    return os.environ.get("GRPO_LORA_SYNC_BASE_EMBED", "0").strip().lower() not in (
        "1",
        "true",
        "yes",
    )


def _rank0() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


@contextlib.contextmanager
def _no_embedding_layers():
    """``save_embedding_layers=False`` for stock (reuses lora_payload's context when available)."""
    try:
        from grpo_library.patches.lora_payload import _no_embedding_layers as ctx
    except Exception:
        ctx = None
    if ctx is not None:
        with ctx():
            yield
        return
    import peft.utils.save_and_load as sal

    orig = sal.get_peft_model_state_dict

    @functools.wraps(orig)
    def _wrapped(model, *args: Any, **kwargs: Any):
        if len(args) < 4:
            kwargs["save_embedding_layers"] = False
        return orig(model, *args, **kwargs)

    sal.get_peft_model_state_dict = _wrapped
    try:
        yield
    finally:
        sal.get_peft_model_state_dict = orig


def _clean(name: str) -> str:
    for p in ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module.", "_orig_mod."):
        name = name.replace(p, "")
    return name


class _Unsupported(Exception):
    """Structural reason the fast path does not apply (rank-symmetric; disables permanently)."""


class _Transient(_Unsupported):
    """Fast path does not apply to this call only (e.g. handles currently unsharded)."""


class _Target:
    __slots__ = ("name", "flat_param", "offset", "numel_in_shard", "shape", "dtype", "numel")

    def __init__(self, name, flat_param, sinfo, shape, dtype):
        self.name = name
        self.flat_param = flat_param
        self.offset = int(sinfo.offset_in_shard) if sinfo.in_shard else 0
        self.numel_in_shard = int(sinfo.numel_in_shard) if sinfo.in_shard else 0
        self.shape = torch.Size(shape)
        self.dtype = dtype
        self.numel = self.shape.numel()


def _peft_supported(peft_model) -> bool:
    cfg = getattr(peft_model, "peft_config", {}).get("default")
    if cfg is None:
        return False
    peft_type = str(getattr(cfg, "peft_type", ""))
    if not peft_type.endswith("LORA") or "ADALORA" in peft_type:
        return False
    if getattr(cfg, "bias", "none") != "none":
        return False
    if getattr(cfg, "modules_to_save", None) or getattr(cfg, "trainable_token_indices", None):
        return False
    try:
        from peft.utils.other import AuxiliaryTrainingWrapper
    except Exception:
        AuxiliaryTrainingWrapper = ()  # type: ignore[assignment]
    if AuxiliaryTrainingWrapper and any(
        isinstance(m, AuxiliaryTrainingWrapper) for m in peft_model.modules()
    ):
        return False
    return True


def _build_plan(module, peft_model):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    mod_names = {id(m): n for n, m in peft_model.named_modules(remove_duplicate=False)}
    groups: dict = {}  # (id(pg), device) -> {"pg", "device", "targets"}
    names = []
    for unit in FSDP.fsdp_modules(module):
        handle = getattr(unit, "_handle", None)
        if handle is None:
            continue
        fp = handle.flat_param
        if not handle.uses_sharded_strategy:
            raise _Unsupported("NO_SHARD handle")
        if any("lora_" in _clean(f"{mn}.{pn}") for pn, _, mn, *_ in fp._shared_param_infos):
            raise _Unsupported("shared LoRA param")
        pg = unit.process_group
        for i, (pn, owner, _mn) in enumerate(fp._param_infos):
            owner_name = mod_names.get(id(owner))
            if owner_name is None:
                raise _Unsupported("param owner not under peft_model")
            name = _clean(f"{owner_name}.{pn}" if owner_name else pn)
            if "lora_" not in name:
                continue
            key = (id(pg), fp.device)
            g = groups.setdefault(key, {"pg": pg, "device": fp.device, "targets": []})
            g["targets"].append(
                _Target(name, fp, fp._shard_param_infos[i], fp._shapes[i], fp.dtype)
            )
            names.append(name)
    if not names:
        raise _Unsupported("no LoRA params in FSDP handles")
    if len(set(names)) != len(names):
        raise _Unsupported("duplicate LoRA FQNs")
    # every LoRA parameter must be FSDP-managed (use_orig_params=True exposes them)
    orig_names = {_clean(n) for n, _ in peft_model.named_parameters() if "lora_" in _clean(n)}
    if orig_names and not orig_names <= set(names):
        raise _Unsupported("LoRA params outside FSDP flat params")

    order = {
        n: i
        for i, n in enumerate(
            _clean(n) for n, _ in peft_model.named_parameters(remove_duplicate=False)
        )
    }
    for g in groups.values():
        dev, pg = g["device"], g["pg"]
        if dev.type == "cpu" and dist.get_backend(pg) == "nccl":
            raise _Unsupported("CPU flat params on an NCCL group")
        tg = g["targets"]
        world = dist.get_world_size(pg)
        local = torch.tensor(
            [t.numel_in_shard * t.dtype.itemsize for t in tg], dtype=torch.int64, device=dev
        )
        allb = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(allb, local, group=pg)
        lens = torch.stack(allb).cpu().tolist()  # [world][n_targets] bytes
        for j, t in enumerate(tg):
            if sum(r[j] for r in lens) != t.numel * t.dtype.itemsize:
                raise _Unsupported(f"shard lengths do not cover {t.name}")
        g["lens"] = lens
        g["seg"] = [sum(r) for r in lens]
        g["max_seg"] = max(max(g["seg"]), 1)
        g["world"] = world
    return {
        "groups": list(groups.values()),
        "order": sorted(names, key=lambda n: order.get(n, 1 << 60)),
        "handles": tuple(
            id(u._handle.flat_param) for u in FSDP.fsdp_modules(module) if u._handle is not None
        ),
    }


def _get_plan(module, peft_model):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    plan = getattr(module, _PLAN_ATTR, None)
    handles = tuple(
        id(u._handle.flat_param) for u in FSDP.fsdp_modules(module) if u._handle is not None
    )
    if plan is None or plan["handles"] != handles:
        plan = _build_plan(module, peft_model)
        setattr(module, _PLAN_ATTR, plan)
    return plan


def _gather_group(g, keep_device: bool = False) -> dict:
    tg, lens, world, max_seg, dev = g["targets"], g["lens"], g["world"], g["max_seg"], g["device"]
    for t in tg:  # must be in the sharded state (not inside forward / summon)
        fp = t.flat_param
        if not hasattr(fp, "_sharded_size") or fp.size() != fp._sharded_size:
            raise _Transient("flat param currently unsharded")
    pieces = [
        t.flat_param.data[t.offset : t.offset + t.numel_in_shard].view(torch.uint8)
        for t in tg
        if t.numel_in_shard
    ]
    local = torch.empty(max_seg, dtype=torch.uint8, device=dev)
    seg = sum(p.numel() for p in pieces)
    if pieces:
        torch.cat(pieces, out=local[:seg])
    del pieces
    gathered = torch.empty(world * max_seg, dtype=torch.uint8, device=dev)
    if dist.get_backend(g["pg"]) == "gloo":
        dist.all_gather(list(gathered.view(world, max_seg).unbind(0)), local, group=g["pg"])
    else:
        dist.all_gather_into_tensor(gathered, local, group=g["pg"])
    del local
    gathered = gathered.view(world, max_seg)

    # Reassemble: target t = concat over ranks (in group-rank order) of that rank's piece.
    # Each target starts at a 16-byte aligned slot so the byte view can be re-typed.
    pad = torch.zeros(_ALIGN, dtype=torch.uint8, device=dev)
    parts, slots, total = [], [], 0
    rank_off = [0] * world
    for j, t in enumerate(tg):
        slots.append(total)
        for r in range(world):
            n = lens[r][j]
            if n:
                parts.append(gathered[r, rank_off[r] : rank_off[r] + n])
                rank_off[r] += n
        nbytes = t.numel * t.dtype.itemsize
        padded = (nbytes + _ALIGN - 1) // _ALIGN * _ALIGN
        if padded != nbytes:
            parts.append(pad[: padded - nbytes])
        total += padded
    if keep_device and dev.type == "cuda":
        # Returned GPU tensors are views into this buffer; it may be CUDA-IPC shared as is
        # (fast sync's first registration goes through the slow path's IPC serializer).
        with non_expandable_segments(restore=_env_expandable_segments()):
            assembled = torch.empty(max(total, 1), dtype=torch.uint8, device=dev)
    else:
        assembled = torch.empty(max(total, 1), dtype=torch.uint8, device=dev)
    torch.cat(parts, out=assembled[:total])
    del parts
    del gathered
    host = assembled.cpu() if (dev.type != "cpu" and not keep_device) else assembled
    del assembled
    out = {}
    for j, t in enumerate(tg):
        nbytes = t.numel * t.dtype.itemsize
        out[t.name] = host[slots[j] : slots[j] + nbytes].view(t.dtype).view(t.shape)
    return out


def _empty_cache() -> None:
    try:
        from verl.utils.device import get_torch_device

        get_torch_device().empty_cache()
    except Exception:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _gather_all(module, keep_device: bool = False):
    peft_model = getattr(module, "_fsdp_wrapped_module", module)
    if not _peft_supported(peft_model):
        raise _Unsupported("unsupported PEFT config")
    plan = _get_plan(module, peft_model)
    full: dict = {}
    for g in plan["groups"]:
        full.update(_gather_group(g, keep_device=keep_device))
    return peft_model, plan, OrderedDict((n, full[n]) for n in plan["order"])


@torch.no_grad()
def collect_lora_params_fast(module) -> OrderedDict:
    """Adapter-only ``collect_lora_params`` for FSDP1 (base_sync_done=True, layered_summon=False).

    Returns ``get_peft_model_state_dict(peft_model, state_dict=<gathered LoRA>,
    save_embedding_layers=False)`` with full unsharded CPU tensors. Raises
    ``_Unsupported`` (before any collective on the unsupported-structure paths) when the
    fast path does not apply. Must be called on all ranks of the FSDP process group.
    """
    import peft.utils.save_and_load as sal

    peft_model, _, state_dict = _gather_all(module)
    out = sal.get_peft_model_state_dict(
        peft_model, state_dict=state_dict, save_embedding_layers=False
    )
    _empty_cache()
    return out


def _normalize_layered_name(name: str) -> str:
    # verl layered_summon_lora_params._normalize_lora_name (applied to clean FQNs)
    return re.sub(r"\.default(?=\.weight$|$)", "", name)


@torch.no_grad()
def _layered_candidates(module, keep_device: bool = False) -> OrderedDict:
    """Name -> full CPU (``keep_device``: FSDP-device) tensor for every name the layered stock path can emit.

    Layered stock names a tensor either via per-layer ``get_peft_model_state_dict``
    (all ``.default`` removed) or via its ``_normalize_lora_name`` (``.default`` removed
    only before ``.weight``/end). Both spellings are offered; they alias the same tensor.
    """
    import peft.utils.save_and_load as sal

    peft_model, _, state_dict = _gather_all(module, keep_device=keep_device)
    out = OrderedDict(
        sal.get_peft_model_state_dict(
            peft_model, state_dict=state_dict, save_embedding_layers=False
        )
    )
    for fqn, value in state_dict.items():
        out.setdefault(_normalize_layered_name(fqn), value)
    if not keep_device:
        _empty_cache()
    return out, list(state_dict)


def _omitted_keys(cand: dict, fqns: list, ref) -> list:
    """PEFT names of gathered LoRA tensors that ``ref`` lacks under both layered spellings."""
    from grpo_library.patches.layered_lora_complete import _is_default_lora, peft_key

    have = set(ref)
    out = []
    for fqn in fqns:
        k = peft_key(fqn)
        if (
            _is_default_lora(fqn)
            and k in cand
            and k not in have
            and _normalize_layered_name(fqn) not in have
        ):
            out.append(k)
            have.add(k)
    return out


def _fast_applicable(module, layered_summon, base_sync_done, preserve_tensor_device) -> bool:
    if _STATE["disabled"] or not _enabled():
        return False
    if not base_sync_done:
        return False
    if preserve_tensor_device:
        # stock preserve == layered_summon_lora_params(preserve_tensor_device=True) for either flag
        if _STATE["disabled_preserve"] or not _preserve_enabled():
            return False
    elif layered_summon:
        if _STATE["disabled_layered"] or not _layered_enabled():
            return False
    elif not _base_embed_filter_on():
        return False
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    return isinstance(module, FSDP) and dist.is_initialized()


def _all_ok(flag: bool) -> bool:
    dev = (
        "cpu" if dist.get_backend() == "gloo" else torch.device("cuda", torch.cuda.current_device())
    )
    t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


def _tensor_equal(x, y) -> bool:
    x = x.full_tensor() if hasattr(x, "full_tensor") else x
    y = y.full_tensor() if hasattr(y, "full_tensor") else y
    return x.dtype == y.dtype and x.shape == y.shape and torch.equal(x.cpu(), y.cpu())


def _equal(a: dict, b: dict) -> bool:
    return set(a) == set(b) and all(_tensor_equal(a[k], b[k]) for k in a)


def _covers(cand: dict, ref: dict) -> bool:
    return all(k in cand and _tensor_equal(cand[k], ref[k]) for k in ref)


def _validate_due(key: str) -> bool:
    every = _validate_every()
    n = _STATE[key]
    return every >= 0 and (n == 1 or (every > 0 and n % every == 0))


_ARG_NAMES = ("module", "layered_summon", "base_sync_done", "preserve_tensor_device")


def _log_once(key: str, out: dict, what: str) -> None:
    if _STATE[key]:
        return
    _STATE[key] = True
    if _rank0():
        n = sum(t.numel() * t.element_size() for t in out.values())
        print(
            f"[grpo] lora_fast_collect: {what} {len(out)} tensors, {n / 2**20:.1f} MiB", flush=True
        )


def _run_full(orig, module, args, kwargs):
    out = collect_lora_params_fast(module)
    _STATE["calls"] += 1
    if _validate_due("calls"):
        with _no_embedding_layers():
            ref = orig(*args, **kwargs)
        if not _all_ok(_equal(out, ref)):
            _STATE["disabled"] = True
            if _rank0():
                print(
                    "[grpo] lora_fast_collect: validation MISMATCH vs stock; disabled", flush=True
                )
            return ref
        if _rank0():
            print(f"[grpo] lora_fast_collect: validated vs stock ({len(out)} tensors)", flush=True)
        del ref
    _log_once("logged", out, "shard-gather")
    return out


def _run_layered(orig, module, args, kwargs, preserve: bool = False):
    # preserve (fast CUDA-IPC sync): same logic, GPU tensors, own key list / counters / kill switch.
    calls, disabled, logged = (
        ("preserve_calls", "disabled_preserve", "logged_preserve")
        if preserve
        else ("layered_calls", "disabled_layered", "logged_layered")
    )
    what = "preserve_tensor_device" if preserve else "layered_summon"
    key = ("preserve", id(module)) if preserve else id(module)
    cand, fqns = _layered_candidates(module, keep_device=preserve)
    _STATE[calls] += 1
    keys = _STATE["layered_keys"].get(key)
    if keys is None or _validate_due(calls):
        # The layered key set/order is learned from stock itself (it depends on which
        # FSDP units verl's prefix walk visits), so the first call always validates.
        # LoRA factors stock omits (e.g. Gemma4 embed_tokens_per_layer when the
        # layered_lora_complete patch is off) are appended after stock's keys.
        with _no_embedding_layers():
            ref = orig(*args, **kwargs)
        extra = _omitted_keys(cand, fqns, ref)
        ok = _all_ok(_covers(cand, ref) and (keys is None or keys == list(ref) + extra))
        if not ok:
            _STATE[disabled] = True
            if _rank0():
                missing = [k for k in ref if k not in cand][:3]
                print(
                    f"[grpo] lora_fast_collect: layered validation MISMATCH vs stock (e.g. missing {missing}); "
                    f"disabled for {what}",
                    flush=True,
                )
            return ref
        _STATE["layered_keys"][key] = list(ref) + extra
        if _rank0():
            print(
                f"[grpo] lora_fast_collect: layered{' preserve' if preserve else ''} validated vs stock "
                f"({len(ref)} tensors"
                + (f", +{len(extra)} omitted by stock appended, e.g. {extra[:2]}" if extra else "")
                + ")",
                flush=True,
            )
        if extra:
            ref = OrderedDict(ref)
            ref.update((k, cand[k]) for k in extra)
        return ref
    out = OrderedDict((k, cand[k]) for k in keys)
    _log_once(
        logged, out, "layered shard-gather" + (" (GPU, preserve_tensor_device)" if preserve else "")
    )
    return out


def _make_wrapper(orig):
    @functools.wraps(orig)
    def collect_lora_params(*args: Any, **kwargs: Any):
        if len(args) > len(_ARG_NAMES) or set(kwargs) - set(_ARG_NAMES):
            return orig(*args, **kwargs)
        bound = dict(zip(_ARG_NAMES, args), **kwargs)
        module = bound.get("module")
        layered = bool(bound.get("layered_summon", False))
        if not _fast_applicable(
            module,
            layered,
            bound.get("base_sync_done", False),
            bound.get("preserve_tensor_device", False),
        ):
            return orig(*args, **kwargs)
        try:
            if bound.get("preserve_tensor_device", False):
                return _run_layered(orig, module, args, kwargs, preserve=True)
            if layered:
                return _run_layered(orig, module, args, kwargs)
            return _run_full(orig, module, args, kwargs)
        except _Unsupported as exc:
            # Checks are rank-symmetric, so every rank takes this branch together.
            if not isinstance(exc, _Transient):
                _STATE["disabled"] = True
            if _rank0():
                print(
                    f"[grpo] lora_fast_collect: not applicable ({exc}); using stock collect",
                    flush=True,
                )
            return orig(*args, **kwargs)

    collect_lora_params._grpo_lora_fast = True  # type: ignore[attr-defined]
    return collect_lora_params


def install_lora_fast_collect() -> None:
    """Wrap verl's ``collect_lora_params`` (fsdp_utils and fsdp_workers bindings). Idempotent.

    Composes with ``lora_payload.install_lora_payload_filter`` in either order: the fast
    path always uses ``save_embedding_layers=False`` and stock fallbacks/validation run
    inside the same ``_no_embedding_layers`` context.
    """
    if not _enabled():
        return
    try:
        import verl.utils.fsdp_utils as fsdp_utils
    except Exception:
        return
    orig = getattr(fsdp_utils, "collect_lora_params", None)
    if orig is None or getattr(orig, "_grpo_lora_fast", False):
        return
    wrapped = _make_wrapper(orig)
    fsdp_utils.collect_lora_params = wrapped
    try:
        import verl.workers.fsdp_workers as fsdp_workers

        if getattr(fsdp_workers, "collect_lora_params", None) is orig:
            fsdp_workers.collect_lora_params = wrapped
    except Exception:
        pass
