"""LoRA-aware fused log-prob/entropy for the FSDP actor (opt-in).

Enable with ``GRPO_FUSED_LORA_LOGPROBS=1``. Default OFF: nothing is patched and
verl's ``_forward_micro_batch`` keeps materializing ``[tokens, vocab]`` logits.

Problem
    ``target_modules: all-linear-and-embedding`` puts a LoRA on ``lm_head``.
    verl's fused path (``actor_rollout_ref.model.use_fused_kernels``) feeds
    ``self.lm_head.weight`` (the frozen base ``W``) to the linear-cross-entropy
    kernel, silently dropping the LoRA delta, so today the actor materializes
    the logits instead (7.75 GiB for one 16k-token micro-batch of a 248k vocab).

Exact reformulation (no new kernel)
    PEFT computes ``logits = h W^T + s * (drop(h) A^T) B^T`` with ``W [V, d]``,
    ``A [r, d]``, ``B [V, r]``, ``s = alpha / r``.  This is one matmul over a
    wider inner dimension::

        logits = [h, s * drop(h) A^T] @ [W, B]^T      # inner dim d + r

    so the unchanged fused kernel runs on ``hidden' = cat([h, s*hA], -1)`` and
    ``weight' = cat([W, B], 1)``.  Autograd flows through the ``cat`` to ``h``,
    ``A`` (via ``hA``) and ``B``; the ``W`` slice of the kernel's weight grad is
    dropped by autograd because ``W`` is frozen.  Triton needs the inner dim to
    be a multiple of 128, so both operands get the same zero padding (exact).

FSDP
    * ``lora_A`` / ``lora_B`` are separate FSDP1 units (verl's LoRA lambda wrap
      policy), so their ``.weight`` is a shard outside their own forward.  We
      therefore *call* them: ``hA = lora_A(drop(h))`` exactly as PEFT does, and
      ``B^T = lora_B(I_r)`` (an ``r x r`` identity; ``[r, V]`` output, negligible).
      Module calls run the FSDP pre-forward all-gather and the pre-backward /
      post-backward (reduce-scatter) hooks.
    * FSDP2 shards ``lm_head`` as its own unit (``_select_fsdp2_wrap_targets``),
      so the whole computation runs *inside* ``lm_head.__call__`` (the forward
      is swapped for the call) and the base ``W`` is unsharded while we read it.
    * Anything we cannot decompose exactly (DoRA/other LoRA variants, lora_B
      bias, base bias, a still-sharded weight, non-Linear heads) falls back to
      the module's own forward + materialized logits, with a one-time warning.

Kernel backend: ``GRPO_FUSED_LORA_BACKEND=triton`` (default; verl
``linear_cross_entropy``, fp32 log-probs) or ``torch`` (verl
``FusedLinearForPPO``; returns log-probs in the activation dtype and
accumulates the weight grad in that dtype, so bf16 on GPU -- use for CPU only).
The launcher maps the env to ``actor_rollout_ref.model.use_fused_kernels=True``
and ``fused_kernel_options.impl_backend``.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

ENV_FLAG = "GRPO_FUSED_LORA_LOGPROBS"
ENV_BACKEND = "GRPO_FUSED_LORA_BACKEND"
_TRITON_ALIGN = 128  # verl kernels.py: ``assert hidden_size % 128 == 0``
# verl routes these model types to their own (non-LoRA-aware) fused forwards.
_NON_DENSE_MODEL_TYPES = ("qwen2_5_vl", "qwen2_vl", "qwen3_vl", "qwen3_vl_moe", "glm4v")

_INSTALLED = False
_WARNED: set[str] = set()


def enabled() -> bool:
    return os.environ.get(ENV_FLAG, "").lower().strip() in ("1", "true", "yes")


def backend() -> str:
    value = os.environ.get(ENV_BACKEND, "triton").lower().strip() or "triton"
    if value not in ("triton", "torch"):
        raise ValueError(f"{ENV_BACKEND} must be 'triton' or 'torch', got {value!r}")
    return value


def _warn_once(key: str, msg: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        warnings.warn(f"fused_lora_logprobs: {msg}", stacklevel=3)


def _unwrap(module: nn.Module) -> nn.Module:
    """Strip FSDP1 wrappers (``FullyShardedDataParallel(module)``) for type checks."""
    while hasattr(module, "_fsdp_wrapped_module"):
        module = module._fsdp_wrapped_module
    return module


def _is_dtensor(tensor: torch.Tensor) -> bool:
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:  # pragma: no cover
        return False
    return isinstance(tensor, DTensor)


def _resolve_head(lm_head: nn.Module) -> tuple[nn.Module, list[str]] | None:
    """Return ``(base_linear, active_lora_adapter_names)`` mirroring PEFT's forward.

    ``None`` means "not exactly decomposable" -> caller falls back.
    """
    try:
        from peft.tuners.lora.layer import LoraLayer
        from peft.utils.other import ModulesToSaveWrapper
    except ImportError:  # pragma: no cover - peft is a hard dependency
        LoraLayer = ModulesToSaveWrapper = ()  # type: ignore[assignment]

    head = _unwrap(lm_head)
    if ModulesToSaveWrapper and isinstance(head, ModulesToSaveWrapper):
        # Same branch as ModulesToSaveWrapper.forward: passthrough -> frozen original,
        # otherwise the trainable copy (its weight grad comes out of the kernel).
        active = list(head.active_adapters)
        if head.disable_adapters or any(a not in head._adapters for a in active) or not active:
            return _resolve_head(head.original_module)
        return _resolve_head(head.modules_to_save[active[0]])

    adapters: list[str] = []
    if LoraLayer and isinstance(head, LoraLayer):
        if head.merged:
            # merged W already contains the delta; with disable_adapters PEFT would
            # unmerge in-place first -> let PEFT's own forward handle that.
            if head.disable_adapters:
                return None
        elif not head.disable_adapters:
            for name in head.active_adapters:
                if name not in head.lora_A:
                    continue
                if name in getattr(head, "lora_variant", {}) or getattr(head, "use_dora", {}).get(
                    name
                ):
                    return None  # DoRA & co. are not a plain low-rank add
                lora_b = _unwrap(head.lora_B[name])
                if not isinstance(lora_b, nn.Linear) or lora_b.bias is not None:
                    return None  # lora_B(I) == B^T only for a bias-free Linear
                adapters.append(name)
        base = head.get_base_layer()
    else:
        base = head

    if type(_unwrap(base)) is not nn.Linear or _unwrap(base).bias is not None:
        return None  # the fused kernels have no bias / custom-head support
    return _unwrap(base), adapters


def lora_augmented_operands(
    lm_head: nn.Module, hidden: torch.Tensor, pad_to: int = 1
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return ``(hidden', weight')`` with ``hidden' @ weight'.T == lm_head(hidden)``.

    Exact up to floating-point rounding. ``None`` when the head cannot be
    decomposed (see ``_resolve_head``) or its weight is not materialized here.
    """
    resolved = _resolve_head(lm_head)
    if resolved is None:
        return None
    base, adapters = resolved
    weight = base.weight
    if _is_dtensor(weight) or weight.dim() != 2 or weight.shape[1] != hidden.shape[-1]:
        return None  # DTensor / FSDP1 flat-param shard: not unsharded in this scope

    head = _unwrap(lm_head)
    h_parts = [hidden]
    w_parts = [weight]
    for name in adapters:
        lora_a, lora_b = head.lora_A[name], head.lora_B[name]
        dropout, scaling = head.lora_dropout[name], head.scaling[name]
        x = head._cast_input_dtype(hidden, lora_a.weight.dtype)  # same cast as PEFT
        h_a = lora_a(dropout(x))  # [..., r]; module call -> FSDP hooks
        eye = torch.eye(h_a.shape[-1], dtype=h_a.dtype, device=h_a.device)
        b_t = lora_b(eye)  # [r, V] == B^T; module call -> FSDP hooks + grad to B
        h_parts.append((h_a * scaling).to(hidden.dtype))
        w_parts.append(b_t.t().to(weight.dtype))

    inner = sum(p.shape[-1] for p in h_parts)
    pad = (-inner) % pad_to
    if pad:
        h_parts.append(hidden.new_zeros(*hidden.shape[:-1], pad))
        w_parts.append(weight.new_zeros(weight.shape[0], pad))
    if len(h_parts) == 1:
        return hidden, weight  # no LoRA on the head, no padding: stock verl inputs
    return torch.cat(h_parts, dim=-1), torch.cat(w_parts, dim=1).contiguous()


def _logprobs_entropy_from_logits(logits: torch.Tensor, labels: torch.Tensor):
    logits = logits.float()
    log_probs = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    entropy = torch.logsumexp(logits, -1) - (logits.softmax(-1) * logits).sum(-1)
    return log_probs, entropy


def _run_kernel(hidden, weight, labels, temperature: float, impl: str):
    if impl == "triton":
        from verl.utils.kernel.linear_cross_entropy import linear_cross_entropy

        log_probs, entropy = linear_cross_entropy(
            hidden.contiguous(), weight, labels.contiguous(), float(temperature), "none"
        )
    else:
        from verl.utils.experimental.torch_functional import FusedLinearForPPO

        log_probs, entropy = FusedLinearForPPO()(hidden, weight, labels, temperature)
    # triton returns flat [N]; keep verl's torch-backend shape (= labels.shape).
    return log_probs.reshape(labels.shape), entropy.reshape(labels.shape)


def _call_as_forward(module: nn.Module, fn: Callable[..., Any], *args: Any) -> Any:
    """Run ``fn(*args)`` through ``module.__call__`` so its (FSDP2) hooks fire."""
    missing = object()
    prev = module.__dict__.get("forward", missing)
    module.forward = fn  # instance attribute shadows the class forward
    try:
        return module(*args)
    finally:
        if prev is missing:
            del module.forward
        else:
            module.forward = prev


def fused_lm_head_logprobs(
    lm_head: nn.Module,
    hidden: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
    impl: str = "triton",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token log-probs and entropy of ``lm_head(hidden) / temperature`` at ``labels``.

    Never materializes ``[tokens, vocab]`` logits unless the head is not
    decomposable (then warns once and uses the module's own forward).
    """
    labels = labels.to(torch.int64)
    orig_forward = type(lm_head).forward

    def _impl(h: torch.Tensor, lab: torch.Tensor):
        ops = lora_augmented_operands(lm_head, h, pad_to=_TRITON_ALIGN if impl == "triton" else 1)
        if ops is None:
            _warn_once(
                f"fallback:{type(_unwrap(lm_head)).__name__}",
                f"lm_head {type(_unwrap(lm_head)).__name__} is not exactly decomposable "
                "(LoRA variant, bias or sharded weight); materializing logits for it.",
            )
            logits = orig_forward(lm_head, h) / temperature
            return _logprobs_entropy_from_logits(logits, lab)
        return _run_kernel(ops[0], ops[1], lab, temperature, impl)

    return _call_as_forward(lm_head, _impl, hidden, labels)


def _make_forward(impl: str):
    """LoRA-aware replacement for verl ``dense_common.forward_with_{impl}_backend``."""

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        cache_position=None,
        logits_to_keep=0,
        temperature: float = 1.0,
        **loss_kwargs,
    ):
        from verl.models.transformers.dense_common import CausalLMOutputForPPO, forward_base_model

        outputs = forward_base_model(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )
        if not return_dict:
            raise NotImplementedError(f"fused_lora_logprobs {impl} forward has to return_dict")
        if labels is not None:
            rolled_labels = torch.roll(labels, shifts=-1, dims=-1)
        elif input_ids is not None:
            rolled_labels = torch.roll(input_ids, shifts=-1, dims=-1)
        else:
            raise RuntimeError("fused_lora_logprobs forward needs labels or input_ids")

        log_probs, entropy = fused_lm_head_logprobs(
            self.lm_head, outputs[0], rolled_labels, temperature, impl
        )
        return CausalLMOutputForPPO(
            log_probs=log_probs,
            entropy=entropy,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    forward.__name__ = f"forward_with_{impl}_backend_lora_aware"
    return forward


def install_fused_lora_logprobs() -> bool:
    """Swap verl's dense fused forwards for the LoRA-aware ones (only if enabled)."""
    global _INSTALLED
    if _INSTALLED:
        return True
    if not enabled():
        return False
    backend()  # validate early
    from verl.models.transformers import dense_common, monkey_patch

    # monkey_patch.patch_forward_with_backends imports these lazily from dense_common.
    dense_common.forward_with_triton_backend = _make_forward("triton")
    dense_common.forward_with_torch_backend = _make_forward("torch")

    orig_patch = monkey_patch.patch_forward_with_backends

    def guarded_patch(model, use_fused_kernels=False, fused_kernels_backend=None):
        if use_fused_kernels:
            cfg = model.config
            text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
            if cfg.model_type in _NON_DENSE_MODEL_TYPES:
                raise NotImplementedError(
                    f"{ENV_FLAG}=1: model_type {cfg.model_type} uses verl's own fused forward, "
                    "which ignores the lm_head LoRA; unset the flag."
                )
            if getattr(text_cfg, "final_logit_softcapping", None):
                raise NotImplementedError(
                    f"{ENV_FLAG}=1: final_logit_softcapping is not supported by the fused "
                    "kernels (logits would be wrong); unset the flag."
                )
            print(
                f"grpo_library: fused LoRA-aware log-probs ({fused_kernels_backend}) for "
                f"{model.__class__.__name__}",
                flush=True,
            )
        return orig_patch(
            model, use_fused_kernels=use_fused_kernels, fused_kernels_backend=fused_kernels_backend
        )

    monkey_patch.patch_forward_with_backends = guarded_patch
    _INSTALLED = True
    return True
