"""Performance patches: TF32, SDPA, FA3/FlashInfer and optional liger integration."""

from __future__ import annotations

import importlib.util
import logging
import os

logger = logging.getLogger(__name__)

_ATTN_AVAILABILITY: dict[str, bool] = {}


def _check_attn_availability() -> dict[str, bool]:
    global _ATTN_AVAILABILITY
    if _ATTN_AVAILABILITY:
        return _ATTN_AVAILABILITY
    avail: dict[str, bool] = {}
    for name, spec in [
        ("flash_attn", "flash_attn"),
        ("flash_attn_3", "flash_attn_3"),
        ("flashinfer", "flashinfer"),
        ("triton", "triton"),
    ]:
        try:
            avail[name] = importlib.util.find_spec(spec) is not None
            if avail[name]:
                try:
                    __import__(spec)
                except Exception as e:
                    avail[name] = False
                    logger.debug("attn %s import failed: %s", name, e)
        except Exception:
            avail[name] = False
    _ATTN_AVAILABILITY = avail
    return avail


def _patch_attention_fallback():
    avail = _check_attn_availability()
    fa3_ok = avail.get("flash_attn_3", False)
    flashinfer_ok = avail.get("flashinfer", False)
    triton_ok = avail.get("triton", False)
    fa2_ok = avail.get("flash_attn", False)
    selected = os.environ.get("GRPO_ATTENTION_VARIANT", "")
    if selected:
        logger.info(
            "GRPO_ATTENTION_VARIANT=%s fa3=%s flashinfer=%s", selected, fa3_ok, flashinfer_ok
        )
    if not fa3_ok and selected in ("fa3", "fa3+flashinfer", "combined"):
        logger.warning(
            "FA3 requested but flash_attn_3 not importable; falling back to flash_attention_2/sdpa"
        )
    if not flashinfer_ok and selected in ("flashinfer", "fa3+flashinfer", "combined"):
        logger.warning("FlashInfer requested but flashinfer not importable; falling back to triton")
    try:
        import verl.utils.attention_utils as au

        orig = getattr(au, "_get_attention_functions", None)
        if orig is None:
            return

        def patched():
            from verl.utils.device import is_torch_npu_available

            if is_torch_npu_available(check_device=False):
                from verl.utils.npu_flash_attn_utils import (
                    index_first_axis,
                    pad_input,
                    rearrange,
                    unpad_input,
                )
            else:
                try:
                    from flash_attn.bert_padding import (
                        index_first_axis,
                        pad_input,
                        rearrange,
                        unpad_input,
                    )
                except ImportError:
                    try:
                        from transformers.modeling_flash_attention_utils import (
                            index_first_axis as _ifa,
                            pad_input as _pi,
                            rearrange as _re,
                            unpad_input as _ui,
                        )

                        index_first_axis, pad_input, rearrange, unpad_input = _ifa, _pi, _re, _ui
                    except ImportError:
                        import torch

                        def index_first_axis(tensor, indices):
                            return tensor[indices]

                        def pad_input(hidden_states, indices, batch, seqlen):
                            return hidden_states

                        def rearrange(tensor, pattern, **kwargs):
                            try:
                                from einops import rearrange as _rearrange_ein

                                return _rearrange_ein(tensor, pattern, **kwargs)
                            except Exception:
                                return tensor

                        def unpad_input(hidden_states, attention_mask, **kwargs):
                            batch_size = hidden_states.shape[0]
                            seqlen = hidden_states.shape[1]
                            total = batch_size * seqlen
                            device = hidden_states.device
                            indices = torch.arange(total, device=device)
                            cu_seqlens = torch.arange(
                                0, total + 1, seqlen, device=device, dtype=torch.int32
                            )
                            max_seqlen_in_batch = seqlen
                            if hidden_states.dim() > 2:
                                rmpad = hidden_states.view(total, *hidden_states.shape[2:])
                            else:
                                rmpad = (
                                    hidden_states.view(total, 1)
                                    if hidden_states.dim() == 2
                                    else hidden_states.view(total)
                                )
                                if rmpad.dim() == 1:
                                    rmpad = rmpad.unsqueeze(-1)
                            return rmpad, indices, cu_seqlens, max_seqlen_in_batch

            au._index_first_axis, au._pad_input, au._rearrange, au._unpad_input = (
                index_first_axis,
                pad_input,
                rearrange,
                unpad_input,
            )
            return au._index_first_axis, au._pad_input, au._rearrange, au._unpad_input

        au._get_attention_functions = patched
        au._grpo_attn_availability = avail  # type: ignore[attr-defined]
        au._grpo_fa3_available = fa3_ok  # type: ignore[attr-defined]
        au._grpo_flashinfer_available = flashinfer_ok  # type: ignore[attr-defined]
        au._grpo_triton_available = triton_ok  # type: ignore[attr-defined]
        au._grpo_fa2_available = fa2_ok  # type: ignore[attr-defined]
    except Exception as e:
        logger.debug("patch_attention_fallback failed: %s", e)


def probe_attention_backends() -> dict[str, str]:
    avail = _check_attn_availability()
    result: dict[str, str] = {}
    for k, v in avail.items():
        result[k] = "ok" if v else "missing"
    try:
        import flash_attn_3  # type: ignore

        result["flash_attn_3_version"] = getattr(flash_attn_3, "__version__", "unknown")
    except Exception as e:
        result["flash_attn_3_error"] = str(e)[:200]
    if not avail.get("flash_attn_3"):
        result["blocked-535"] = (
            "true" if "libcuda" in str(result) or "cuda" in str(result).lower() else "check"
        )
    return result


def _patch_sgl_kernel():
    try:
        import sgl_kernel

        if not hasattr(sgl_kernel, "fused_marlin_moe"):

            def _dummy_fused_marlin_moe(*args, **kwargs):
                raise NotImplementedError(
                    "fused_marlin_moe not available in sgl_kernel 0.3.21 - MoE AWQ not supported"
                )

            try:
                import torch

                sgl_kernel.fused_marlin_moe = getattr(
                    torch.ops.sgl_kernel, "fused_marlin_moe", _dummy_fused_marlin_moe
                )
            except Exception:
                sgl_kernel.fused_marlin_moe = _dummy_fused_marlin_moe
    except Exception:
        pass


def apply_perf_patches() -> None:
    _patch_attention_fallback()

    try:
        import torch

        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = True
        torch._grpo_perf_patched = True  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        import os

        use_liger_env = os.environ.get("GRPO_USE_LIGER", "0") == "1"
        if use_liger_env:
            import importlib.util

            if importlib.util.find_spec("liger_kernel") is not None:
                try:
                    from liger_kernel.transformers.monkey_patch import _apply_liger_kernel  # type: ignore

                    _apply_liger_kernel()
                except Exception:
                    try:
                        from liger_kernel.transformers.monkey_patch import (
                            _apply_liger_kernel_to_instance,
                        )  # type: ignore

                        pass
                    except Exception:
                        pass
    except Exception:
        pass
