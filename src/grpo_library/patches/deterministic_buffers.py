"""Deterministic buffer order so FSDP ``sync_module_states`` does not scramble buffers.

verl wraps the actor with ``FSDP(..., sync_module_states=True)``, which broadcasts rank 0's
parameters AND buffers to all ranks as one coalesced, *positional* list
(``module.buffers()`` order). Some HF modules register buffers while iterating a ``set``:
``Gemma4TextRotaryEmbedding.__init__`` loops over ``set(config.layer_types)`` and registers
``{full,sliding}_attention[_original]_inv_freq``. String hashing is randomized per process,
so the registration order differs between ranks; the broadcast then writes rank 0's
full-attention RoPE table into another rank's sliding-attention buffer (and vice versa, with
the 256- vs 128-entry shape mismatch leaving one buffer partly zero). Those ranks compute
old_log_prob, ref log-prob and the policy gradient with wrong RoPE: measured on Gemma4-26B,
mean |p_train - p_rollout| 0.11 on the affected ranks vs 0.004 on the others, a different
random subset of ranks each launch (3/8 and 5/8 in two runs).

Fix: at the end of every ``PreTrainedModel.__init__`` (``post_init``), reorder each module's
``_buffers`` by name. Values are untouched; only iteration order becomes identical on every
rank. ``load_state_dict``/safetensors loading is key-based, so nothing else changes.
Disable with ``GRPO_DETERMINISTIC_BUFFER_ORDER=0``.
"""

from __future__ import annotations

import functools
import logging
import os

logger = logging.getLogger(__name__)

_INSTALLED = False


def _enabled() -> bool:
    return os.environ.get("GRPO_DETERMINISTIC_BUFFER_ORDER", "1").lower().strip() not in (
        "0",
        "false",
        "no",
    )


def sort_module_buffers(model) -> int:
    """Sort ``_buffers`` of every submodule by name. Returns how many modules were reordered."""
    changed = 0
    for mod in model.modules():
        bufs = mod._buffers
        if len(bufs) < 2:
            continue
        names = list(bufs.keys())
        if names == sorted(names):
            continue
        items = sorted(bufs.items())
        bufs.clear()
        bufs.update(items)
        changed += 1
    return changed


def install_deterministic_buffer_order() -> bool:
    global _INSTALLED
    if _INSTALLED or not _enabled():
        return False
    try:
        from transformers import PreTrainedModel
    except Exception:  # transformers missing: nothing to patch
        return False
    orig = PreTrainedModel.post_init
    if getattr(orig, "_grpo_sorted_buffers", False):
        _INSTALLED = True
        return True

    @functools.wraps(orig)
    def post_init(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        try:
            sort_module_buffers(self)
        except Exception:  # never break model construction over an ordering nicety
            logger.warning("deterministic_buffers: could not sort buffers", exc_info=True)
        return out

    post_init._grpo_sorted_buffers = True  # type: ignore[attr-defined]
    PreTrainedModel.post_init = post_init
    _INSTALLED = True
    logger.info("deterministic_buffers: PreTrainedModel.post_init sorts module buffers")
    return True
