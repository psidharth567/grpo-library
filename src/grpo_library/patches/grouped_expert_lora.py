"""Routed grouped-GEMM LoRA for MoE expert tensors in the verl actor.

PEFT ``ParamWrapper`` (used for ``target_parameters`` on 3-D expert weights)
materializes ``W + B@A`` for the *whole* expert tensor on every forward. The
vendored verl ``_fsdp_safe_lora_parameter_forward`` keeps that shape, so
autograd saves a full copy of every layer's expert weights as an activation
and computes a full-finetune-cost weight gradient ``[E, out, in]`` just to
back-propagate into the rank-4 factors.

This patch replaces the forward for expert modules only (``Gemma4TextExperts``,
``Qwen3_5MoeExperts``) with the finetune-library formulation:

    y = grouped_mm(x, W) + grouped_mm(grouped_mm(x, A_e), B_e) * scale

applied to routed tokens, sorted by expert. Base weights are read-only, the
delta is never materialized, and only ``[tokens, rank]`` intermediates are
saved. State-dict names, PEFT config, merge, and the SGLang sync manifest are
unchanged because the ``ParamWrapper`` objects and their ``lora_A``/``lora_B``
factors are untouched. Non-expert ``ParamWrapper`` targets fall through to
verl's FSDP-safe forward.

Opt-in with ``GRPO_GROUPED_EXPERT_LORA=1``. Default off: at production scale
(Gemma4-26B / Qwen3.5-35B EP8, 256 rollouts, grad-ckpt, 8k tok/GPU) it measured
no end-to-end gain (update_actor 17.2 s vs 17.1 s, same peak memory), because the
default path already runs the base experts through grouped_mm; the earlier
1714 ms -> 19 ms microbench compared against an eager per-expert loop.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
from torch.nn import functional as F

logger = logging.getLogger(__name__)

EXPERT_MODULE_NAMES = frozenset({"Gemma4TextExperts", "Qwen3_5MoeExperts"})

_INSTALLED = False
_LOGGED_ROUTED = False


def _enabled() -> bool:
    return os.environ.get("GRPO_GROUPED_EXPERT_LORA", "0").lower().strip() in ("1", "true", "yes")


def _unwrap_expert_layers(wrapper: Any) -> tuple[Any, dict[str, Any]] | None:
    """Walk nested ParamWrappers down to the HF experts module."""
    from peft.tuners.lora.layer import ParamWrapper

    wrappers: list[Any] = []
    layer: Any = wrapper
    while isinstance(layer, ParamWrapper):
        wrappers.append(layer)
        layer = layer.base_layer
    if layer.__class__.__name__ not in EXPERT_MODULE_NAMES:
        return None
    by_param = {w.parameter_name: w for w in wrappers}
    if "gate_up_proj" not in by_param or "down_proj" not in by_param:
        return None
    return layer, by_param


def _grouped_linear(x: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    # weight: [E, out, in]; _grouped_mm is not an autocast op, so match dtypes here.
    if x.dtype != weight.dtype:
        x = x.to(dtype=weight.dtype)
    return torch._grouped_mm(x, weight.transpose(-2, -1), offs=offsets)


def _expert_lora_delta(wrapper: Any, x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor | None:
    """Routed low-rank update: grouped_mm(grouped_mm(x, A_e), B_e) * scaling.

    PEFT stores A as [E*r, in] and B as [out, E*r]. Hopper grouped GEMM needs
    8-aligned strides, so the rank is zero-padded for the kernel view only.
    """
    total: torch.Tensor | None = None
    for adapter in wrapper.active_adapters:
        if adapter not in wrapper.lora_A:
            continue
        weight_a = wrapper.lora_A[adapter].weight
        weight_b = wrapper.lora_B[adapter].weight
        experts = wrapper.num_experts
        rank = weight_a.shape[0] // experts
        expert_a = weight_a.reshape(experts, rank, weight_a.shape[-1])
        expert_b = weight_b.reshape(weight_b.shape[0], rank, experts).permute(2, 0, 1)
        padded = ((rank + 7) // 8) * 8
        if padded != rank:
            expert_a = F.pad(expert_a, (0, 0, 0, padded - rank))
            expert_b = F.pad(expert_b, (0, padded - rank))
        expert_b = expert_b.contiguous()
        after_a = _grouped_linear(x, expert_a, offsets)
        delta = _grouped_linear(after_a, expert_b, offsets) * wrapper.scaling[adapter]
        total = delta if total is None else total + delta
    return total


def _routed_forward(
    base: Any,
    gate_wrapper: Any,
    down_wrapper: Any,
    x: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    num_tokens, hidden_dim = x.shape
    top_k = top_k_index.shape[-1]
    token_index = (
        torch.arange(num_tokens, device=x.device).unsqueeze(1).expand(-1, top_k).reshape(-1)
    )
    expert_index = top_k_index.reshape(-1)
    permutation = torch.argsort(expert_index)
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(permutation.numel(), device=x.device)

    sorted_experts = expert_index[permutation]
    current = x[token_index[permutation]]
    counts = torch.bincount(sorted_experts, minlength=base.num_experts)
    offsets = counts.cumsum(0, dtype=torch.int32)

    gate_up = _grouped_linear(current, base.gate_up_proj, offsets)
    delta = _expert_lora_delta(gate_wrapper, current, offsets)
    if delta is not None:
        gate_up = gate_up + delta
    gate, up = gate_up.chunk(2, dim=-1)
    intermediate = base.act_fn(gate) * up
    current = _grouped_linear(intermediate, base.down_proj, offsets)
    delta = _expert_lora_delta(down_wrapper, intermediate, offsets)
    if delta is not None:
        current = current + delta

    sorted_weights = top_k_weights.reshape(-1)[permutation]
    current = current * sorted_weights.unsqueeze(-1).to(current.dtype)
    current = current[inverse].reshape(num_tokens, top_k, hidden_dim)
    # Deterministic ascending-expert accumulation (matches HF eager ordering).
    expert_order = torch.argsort(top_k_index, dim=-1)
    current = current.gather(1, expert_order.unsqueeze(-1).expand(-1, -1, hidden_dim))
    final = torch.zeros(num_tokens, hidden_dim, dtype=x.dtype, device=x.device)
    for pos in range(top_k):
        final.add_(current[:, pos].to(dtype=x.dtype))
    return final


def _fallback_forward(self, inputs, *args, **kwargs):
    try:
        from verl.utils import fsdp_utils

        fn = getattr(fsdp_utils, "_fsdp_safe_lora_parameter_forward", None)
    except ImportError:
        fn = None
    if fn is not None:
        return fn(self, inputs, *args, **kwargs)
    from peft.tuners.lora.layer import ParamWrapper

    return ParamWrapper._grpo_orig_forward(self, inputs, *args, **kwargs)  # type: ignore[attr-defined]


def _param_wrapper_forward(self, inputs, *args, **kwargs):
    adapter_names = kwargs.get("adapter_names")
    if self.disable_adapters or self.merged or adapter_names is not None:
        return _fallback_forward(self, inputs, *args, **kwargs)
    unwrapped = _unwrap_expert_layers(self)
    if unwrapped is None or len(args) < 2:
        return _fallback_forward(self, inputs, *args, **kwargs)
    base, by_param = unwrapped
    # Only the outermost wrapper runs the routed path; inner wrappers are
    # consumed here so their delta is applied exactly once.
    top_k_index, top_k_weights = args[0], args[1]
    global _LOGGED_ROUTED
    if not _LOGGED_ROUTED:
        _LOGGED_ROUTED = True
        print(
            f"[grpo] grouped_expert_lora: routed path active ({base.__class__.__name__})",
            flush=True,
        )
    return _routed_forward(
        base, by_param["gate_up_proj"], by_param["down_proj"], inputs, top_k_index, top_k_weights
    )


def install_grouped_expert_lora() -> None:
    """Install before verl builds the model (worker_setup) so the guard wins."""
    global _INSTALLED
    if _INSTALLED:
        return
    if not _enabled():
        logger.info("grouped_expert_lora: off (opt in with GRPO_GROUPED_EXPERT_LORA=1)")
        return
    try:
        from peft.tuners.lora.layer import ParamWrapper
    except ImportError:
        return
    if not hasattr(ParamWrapper, "_grpo_orig_forward"):
        ParamWrapper._grpo_orig_forward = ParamWrapper.forward  # type: ignore[attr-defined]
    ParamWrapper.forward = _param_wrapper_forward
    # verl's mark_lora_parameter_factors_for_parent_fsdp would otherwise
    # overwrite forward with the delta-materializing version.
    ParamWrapper._verl_fsdp_safe_forward_enabled = True  # type: ignore[attr-defined]
    _INSTALLED = True
    names = sorted(EXPERT_MODULE_NAMES)
    print(f"[grpo] grouped_expert_lora: routed grouped-GEMM LoRA installed for {names}", flush=True)
