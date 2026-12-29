"""Keep the frozen base embed_tokens / lm_head weights out of the per-step LoRA sync.

With ``target_modules`` containing embedding layers (``all-linear-and-embedding``
expands to ``model.embed_tokens`` and ``lm_head``), PEFT's
``get_peft_model_state_dict(save_embedding_layers="auto")`` turns embedding saving
on and adds the *base* ``embed_tokens.base_layer.weight`` / ``lm_head.base_layer.weight``
to the adapter state dict. verl's ``collect_lora_params`` uses that dict as the
per-step sync payload, so every step all-gathers, copies to CPU and back, and
CUDA-IPC-shares two frozen vocab x hidden tensors (Qwen3-8B: 2 x 1.16 GiB of the
2.5 GiB payload). SGLang's LoRA buffer loader only reads ``lora_A`` / ``lora_B`` /
``lora_embedding_*`` names and silently drops them (``mem_pool.load_lora_weight_to_buffer``).

Fix: while ``collect_lora_params`` runs with ``base_sync_done=True`` (the adapter-only
sync), call PEFT with ``save_embedding_layers=False``. The LoRA factors of the
embedding and lm_head (``lora_embedding_A/B``, ``lm_head.lora_A/B``) and any
``modules_to_save`` copies are still included. Checkpoint saving is unaffected (it
does not go through ``collect_lora_params``). Disable with ``GRPO_LORA_SYNC_BASE_EMBED=1``.
"""

from __future__ import annotations

import contextlib
import functools
import os
from typing import Any

_LOGGED = False


def _enabled() -> bool:
    return os.environ.get("GRPO_LORA_SYNC_BASE_EMBED", "0").strip().lower() not in (
        "1",
        "true",
        "yes",
    )


@contextlib.contextmanager
def _no_embedding_layers():
    import peft.utils.save_and_load as sal

    orig = sal.get_peft_model_state_dict
    if getattr(orig, "_grpo_no_embed", False):
        yield
        return

    @functools.wraps(orig)
    def get_peft_model_state_dict(model, *args: Any, **kwargs: Any):
        # positional order: state_dict, adapter_name, unwrap_compiled, save_embedding_layers
        if len(args) < 4:
            kwargs["save_embedding_layers"] = False
        return orig(model, *args, **kwargs)

    get_peft_model_state_dict._grpo_no_embed = True  # type: ignore[attr-defined]
    sal.get_peft_model_state_dict = get_peft_model_state_dict
    try:
        yield
    finally:
        sal.get_peft_model_state_dict = orig


def install_lora_payload_filter() -> None:
    """Wrap verl's ``collect_lora_params`` (both the fsdp_utils and fsdp_workers bindings)."""
    if not _enabled():
        return
    try:
        import verl.utils.fsdp_utils as fsdp_utils
    except Exception:
        return
    orig = getattr(fsdp_utils, "collect_lora_params", None)
    if orig is None or getattr(orig, "_grpo_no_embed", False):
        return

    @functools.wraps(orig)
    def collect_lora_params(*args: Any, **kwargs: Any):
        global _LOGGED
        if not kwargs.get("base_sync_done", False):
            return orig(*args, **kwargs)
        with _no_embedding_layers():
            out = orig(*args, **kwargs)
        if not _LOGGED:
            _LOGGED = True
            try:
                import torch.distributed as dist

                if not dist.is_initialized() or dist.get_rank() == 0:
                    n = sum(t.numel() * t.element_size() for t in out.values())
                    print(
                        f"[grpo] lora_payload: adapter-only sync without base embed/lm_head: "
                        f"{len(out)} tensors, {n / 2**20:.1f} MiB",
                        flush=True,
                    )
            except Exception:
                pass
        return out

    collect_lora_params._grpo_no_embed = True  # type: ignore[attr-defined]
    fsdp_utils.collect_lora_params = collect_lora_params
    try:
        import verl.workers.fsdp_workers as fsdp_workers

        if getattr(fsdp_workers, "collect_lora_params", None) is orig:
            fsdp_workers.collect_lora_params = collect_lora_params
    except Exception:
        pass
