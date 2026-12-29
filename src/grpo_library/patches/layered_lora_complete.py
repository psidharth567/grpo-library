"""Complete verl's ``layered_summon_lora_params`` with the LoRA factors it silently drops.

Root cause: layered stock collects LoRA from (1) the decoder-layer FSDP units found by a
fixed prefix walk, (2) separately wrapped ``lora_A``/``lora_B``/``lora_embedding_*``
*modules*, and (3) a root-unit phase that keeps only names matching a hard-coded
whitelist (``.embed_tokens.``, ``lm_head``, ``.visual.pos_embed.``). PEFT embedding
adapters are ``nn.ParameterDict`` entries (``lora_embedding_A/B.default``), not modules,
so a LoRA'd embedding that is not inside a decoder layer lives in the ROOT flat param.
Gemma4's per-layer input table ``language_model.embed_tokens_per_layer`` is such an
embedding: (1) never visits it (not under ``...layers.``), (2) skips it (not a module),
and (3) rejects it (``".embed_tokens." not in "...embed_tokens_per_layer.lora_..."``).
Anything else root-owned outside the whitelist (other root embeddings, parent-owned
``target_parameters`` factors of root modules) is dropped the same way. The non-layered
path (``get_peft_model_state_dict`` under a full root summon) is complete.

Fix: wrap the installed ``layered_summon_lora_params`` (outermost, i.e. around grpo's
bucketed replacement too). After it returns, every LoRA parameter of the PEFT model whose
name is not in the result (in either spelling the layered path uses) is gathered (the
``lora_fast_collect`` shard gather: one all_gather of adapter bytes, no base weights;
fallback: a ``recurse=False`` root summon for root-owned params) and APPENDED under its
``get_peft_model_state_dict`` name. Existing keys, values and order are untouched; when
nothing is missing (every non-Gemma-PLE model tested) no collective is issued at all.
``preserve_tensor_device=True`` (fast sync) gets device clones, otherwise CPU tensors.

Env: ``GRPO_LAYERED_LORA_COMPLETE=0`` disables.
"""

from __future__ import annotations

import functools
import logging
import os
import re
from collections import OrderedDict
from typing import Any

logger = logging.getLogger(__name__)

_MARK = "_grpo_layered_complete"
_INNER = "_grpo_layered_complete_inner"
_LOGGED: set = set()


def _enabled() -> bool:
    return os.environ.get("GRPO_LAYERED_LORA_COMPLETE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
    )


def _verl_normalize(name: str) -> str:
    # verl layered_summon_lora_params._normalize_lora_name on a clean FQN
    return re.sub(r"\.default(?=\.weight$|$)", "", name)


def peft_key(fqn: str, adapter: str = "default") -> str:
    """PEFT ``get_peft_model_state_dict`` spelling (``remove_adapter_name``) of a LoRA FQN."""
    if "." not in fqn:
        return fqn
    if fqn.endswith(f".{adapter}"):
        return fqn[: -len(adapter) - 1]
    key, _, suffix = fqn.rpartition(".")
    return f"{re.sub(re.escape(f'.{adapter}') + '$', '', key)}.{suffix}"


def _is_default_lora(fqn: str) -> bool:
    return "lora_" in fqn and (".default." in fqn or fqn.endswith(".default"))


def missing_lora_names(peft_model, keys) -> list:
    """Clean LoRA FQNs of ``peft_model`` not present in ``keys`` under either layered spelling."""
    from grpo_library.patches.lora_fast_collect import _clean

    have = set(keys)
    out = []
    for n, _ in peft_model.named_parameters():
        fqn = _clean(n)
        if not _is_default_lora(fqn):
            continue
        if peft_key(fqn) in have or _verl_normalize(fqn) in have:
            continue
        out.append(fqn)
    return out


def _gather_missing(fsdp_module, peft_model, missing):
    """{clean fqn: full tensor} for ``missing`` (collective; all ranks)."""
    from grpo_library.patches import lora_fast_collect as lfc

    try:
        _, _, full = lfc._gather_all(fsdp_module)
        got = {n: full[n] for n in missing if n in full}
        if len(got) == len(missing):
            return got, "shard-gather"
    except lfc._Unsupported:
        pass
    # Fallback: root-owned params become full-size inside a non-recursive root summon.
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    handle = getattr(fsdp_module, "_handle", None)
    root = set()
    if handle is not None:
        root = {lfc._clean(f) for f in getattr(handle.flat_param, "_fqns", ())}
    want = [n for n in missing if n in root]
    got = {}
    if want:
        with FSDP.summon_full_params(fsdp_module, recurse=False, writeback=False):
            params = {lfc._clean(n): p for n, p in peft_model.named_parameters()}
            for n in want:
                p = params[n]
                p = p.full_tensor() if hasattr(p, "full_tensor") else p
                got[n] = p.detach().clone()
    return got, "root-summon"


def complete_layered_lora(fsdp_module, params, preserve_tensor_device: bool = False):
    """Return ``params`` + every LoRA factor it omits (appended, PEFT names). Collective-safe."""
    if not _enabled() or not isinstance(params, dict):
        return params
    try:
        import torch
        import torch.distributed as dist
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    except Exception:
        return params
    if not isinstance(fsdp_module, FSDP):
        return params
    peft_model = getattr(fsdp_module, "_fsdp_wrapped_module", fsdp_module)
    if not hasattr(peft_model, "peft_config"):
        return params
    missing = missing_lora_names(peft_model, params.keys())  # rank-symmetric: same keys everywhere
    if not missing:
        return params
    import peft.utils.save_and_load as sal

    with torch.no_grad():
        got, how = _gather_missing(fsdp_module, peft_model, missing)
        if not got:
            return params
        named = sal.get_peft_model_state_dict(
            peft_model, state_dict=got, save_embedding_layers=False
        )
        out = OrderedDict(params)
        dev = None
        if preserve_tensor_device and torch.cuda.is_available():
            dev = torch.device("cuda", torch.cuda.current_device())
        added = []
        for fqn in missing:  # named-parameter order
            k = peft_key(fqn)
            if fqn not in got or k not in named or k in out:
                continue
            v = named[k]
            out[k] = v.to(dev).clone() if dev is not None else v.cpu().clone()
            added.append(k)
    lost = [n for n in missing if n not in got]
    tag = (len(added), len(lost))
    if tag not in _LOGGED and (not dist.is_initialized() or dist.get_rank() == 0):
        _LOGGED.add(tag)
        print(
            f"[grpo] layered_lora_complete: appended {len(added)} LoRA tensors omitted by layered summon "
            f"({how}; e.g. {added[:2]})"
            + (f"; could NOT recover {len(lost)} (e.g. {lost[:2]})" if lost else ""),
            flush=True,
        )
    return out


def wrap_layered_summon(fn):
    """Wrap a ``layered_summon_lora_params``-compatible function (idempotent)."""
    if getattr(fn, _MARK, False):
        return fn

    @functools.wraps(fn)
    def layered_summon_lora_params(fsdp_module, *args: Any, **kwargs: Any):
        out = fn(fsdp_module, *args, **kwargs)
        preserve = bool(kwargs.get("preserve_tensor_device", args[0] if args else False))
        return complete_layered_lora(fsdp_module, out, preserve_tensor_device=preserve)

    setattr(layered_summon_lora_params, _MARK, True)
    setattr(layered_summon_lora_params, _INNER, fn)
    return layered_summon_lora_params


def install_layered_lora_complete() -> None:
    """Wrap verl's ``layered_summon_lora_params`` (fsdp_utils + fsdp_workers bindings). Idempotent.

    Must be the outermost LoRA-collection wrapper of this function (``bucketed_summon``
    re-installs it after replacing the function), so every implementation is completed.
    """
    if not _enabled():
        return
    try:
        import verl.utils.fsdp_utils as fsdp_utils
    except Exception:
        return
    cur = getattr(fsdp_utils, "layered_summon_lora_params", None)
    if cur is None or getattr(cur, _MARK, False):
        return
    wrapped = wrap_layered_summon(cur)
    fsdp_utils.layered_summon_lora_params = wrapped
    try:
        import verl.workers.fsdp_workers as fsdp_workers

        if getattr(fsdp_workers, "layered_summon_lora_params", None) is cur:
            fsdp_workers.layered_summon_lora_params = wrapped
    except Exception:
        pass
