"""Sequence boundaries for linear-attention (GatedDeltaNet) layers under remove-padding.

verl's ``use_remove_padding=True`` actor forward packs a micro-batch into one row and calls
the HF model with ``attention_mask=None`` and per-sequence ``position_ids`` only
(``dp_actor._forward_micro_batch``). Full-attention layers recover the boundaries from the
position ids (transformers ``find_packed_sequence_indices`` -> block-diagonal mask), but the
GatedDeltaNet layers of the hybrid Qwen3.5 / Qwen3-Next models only honour boundaries passed
as kwargs: ``cu_seq_lens_q`` (FLA ``chunk_gated_delta_rule``) and ``seq_idx`` (causal conv1d).
Nobody passes them, so every packed sequence after the first inherits the recurrent state
and the conv context of the sequence before it. In training this made old_log_prob / the
policy-gradient log-probs disagree with SGLang (which runs each request separately):
mean |p_train - p_rollout| 0.10 vs 0.004 dense, trainer log-ppl 0.34 vs rollout 0.14.

This patch:
  1. wraps the text-model forward: for packed input (no attention mask, no cache, batch 1,
     position ids restarting) it derives ``cu_seq_lens_{q,k}``, ``max_length_{q,k}`` and
     ``seq_idx`` exactly the way transformers derives the packed mask, and forwards them.
     (sdpa ignores these kwargs; flash-attention uses them as varlen boundaries, which is the
     same semantics.)
  2. gives GatedDeltaNet a boundary-aware conv when the ``causal_conv1d`` package is absent
     (the HF torch fallback ignores ``seq_idx``; the grpo image ships causal-conv1d). It inserts ``kernel-1`` zero columns
     between sequences and runs the same depthwise ``F.conv1d`` -> identical to running the
     sequences separately.
Unpacked calls (generation, padded batches, single sequence) are unchanged.
Disable with ``GRPO_PACKED_LINEAR_ATTN_FIX=0``.
"""

from __future__ import annotations

import functools
import importlib
import logging
import os

logger = logging.getLogger(__name__)

_INSTALLED = False

# (module, text-model class, GatedDeltaNet class)
_TARGETS = (
    (
        "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
        "Qwen3_5MoeTextModel",
        "Qwen3_5MoeGatedDeltaNet",
    ),
    ("transformers.models.qwen3_5.modeling_qwen3_5", "Qwen3_5TextModel", "Qwen3_5GatedDeltaNet"),
    (
        "transformers.models.qwen3_next.modeling_qwen3_next",
        "Qwen3NextModel",
        "Qwen3NextGatedDeltaNet",
    ),
)


def _enabled() -> bool:
    return os.environ.get("GRPO_PACKED_LINEAR_ATTN_FIX", "1").lower().strip() not in (
        "0",
        "false",
        "no",
    )


def packed_kwargs(position_ids):
    """Boundary kwargs for a packed [1, T] (or [C, 1, T] mrope) position-id tensor, else None.

    Same rule as transformers ``find_packed_sequence_indices``: a new sequence starts wherever
    the position does not increase by exactly 1.
    """
    import torch

    p = position_ids
    if p is None:
        return None
    if p.ndim == 3:  # mrope (C, B, T): row 0 is the text/temporal position
        p = p[0]
    if p.ndim != 2 or p.shape[0] != 1 or p.shape[1] < 2:
        return None
    p = p[0]
    starts = torch.nonzero(p[1:] - p[:-1] != 1).flatten() + 1
    if starts.numel() == 0:
        return None  # a single sequence: nothing leaks
    total = p.shape[0]
    cu = torch.cat([starts.new_zeros(1), starts, starts.new_full((1,), total)]).to(torch.int32)
    lens = cu[1:] - cu[:-1]
    max_len = int(lens.max())
    seq_idx = torch.repeat_interleave(
        torch.arange(lens.numel(), device=p.device, dtype=torch.int32), lens
    )[None]
    return {
        "cu_seq_lens_q": cu,
        "cu_seq_lens_k": cu,
        "max_length_q": max_len,
        "max_length_k": max_len,
        "seq_idx": seq_idx,
    }


def seq_aware_causal_conv1d(x, weight, bias=None, activation=None, seq_idx=None, **_unused):
    """Drop-in for ``causal_conv1d_fn`` (x [B, D, T], weight [D, K]) honouring ``seq_idx``."""
    import torch
    import torch.nn.functional as F

    _, dim, total = x.shape
    k = weight.shape[-1]
    w = weight.unsqueeze(1)
    if seq_idx is None or k == 1:
        y = F.conv1d(x, w, bias, padding=k - 1, groups=dim)[..., :total]
    else:
        if x.shape[0] != 1:
            raise ValueError("seq_idx with batch > 1 is not supported (packed input is [1, T])")
        seq = seq_idx[0].long()
        seq = seq - seq[0]
        idx = torch.arange(total, device=x.device) + (k - 1) * seq
        padded_len = total + (k - 1) * int(seq[-1])
        xp = x.new_zeros(x.shape[0], dim, padded_len).index_copy(2, idx, x)
        y = F.conv1d(xp, w, bias, padding=k - 1, groups=dim)[..., :padded_len].index_select(2, idx)
    if activation in ("silu", "swish"):
        y = F.silu(y)
    elif activation is not None:
        raise ValueError(f"unsupported activation {activation!r}")
    return y


def _wrap_text_forward(orig, gdn_cls):
    @functools.wraps(orig)
    def forward(self, *args, **kwargs):
        if (
            not args
            and kwargs.get("attention_mask") is None
            and kwargs.get("past_key_values") is None
            and "cu_seq_lens_q" not in kwargs
        ):
            extra = packed_kwargs(kwargs.get("position_ids"))
            if extra is not None:
                if not getattr(self, "_grpo_seq_conv", False):
                    # Set on the instances (not via a class-level forward patch): works for
                    # models built before or after install. With the causal-conv1d package
                    # installed HF already binds its kernel, which honours seq_idx.
                    fallback = 0
                    for mod in self.modules():
                        if isinstance(mod, gdn_cls) and getattr(mod, "causal_conv1d_fn", 0) is None:
                            mod.causal_conv1d_fn = seq_aware_causal_conv1d
                            fallback += 1
                    logger.warning(
                        "packed_linear_attn: packed input -> boundaries passed; conv path: %s",
                        f"torch fallback ({fallback} layers)"
                        if fallback
                        else "causal-conv1d kernel",
                    )
                    impl = getattr(self.config, "_attn_implementation", None)
                    if (
                        impl not in ("flash_attention_2", "flash_attention_3")
                        and kwargs.get("use_cache") is not False
                    ):
                        # sdpa derives the packed (block-diagonal) mask from position ids only
                        # without a cache. verl's actor passes use_cache=False (correct: tiny
                        # Qwen3.5-arch, packed vs separate 3.7e-3); with use_cache=True it
                        # mixes sequences (0.6). FA2/FA3 get explicit boundaries (exact).
                        logger.warning(
                            "packed_linear_attn: packed input with attn_implementation=%s and "
                            "use_cache!=False; full-attention layers may mix packed sequences",
                            impl,
                        )
                    self._grpo_seq_conv = True
                kwargs.update(extra)
        return orig(self, *args, **kwargs)

    forward._grpo_packed_linear_attn = True  # type: ignore[attr-defined]
    return forward


def install_packed_linear_attn_fix() -> list[str]:
    """Patch every available hybrid linear-attention model. Returns the patched class names."""
    global _INSTALLED
    if _INSTALLED or not _enabled():
        return []
    patched: list[str] = []
    for mod_name, text_cls, gdn_cls in _TARGETS:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        text = getattr(mod, text_cls, None)
        gdn = getattr(mod, gdn_cls, None)
        if text is None or gdn is None:
            continue
        if getattr(mod, "chunk_gated_delta_rule", None) is None:
            # torch fallback ignores cu_seqlens; boundaries would still leak.
            logger.warning(
                "packed_linear_attn: %s has no FLA kernel; packed GDN not fixed", mod_name
            )
        if not getattr(text.forward, "_grpo_packed_linear_attn", False):
            text.forward = _wrap_text_forward(text.forward, gdn)
        patched.append(text_cls)
    _INSTALLED = True
    if patched:
        logger.info("packed_linear_attn: installed for %s", ", ".join(patched))
    return patched
