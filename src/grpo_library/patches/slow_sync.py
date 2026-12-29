"""Slow-sync (no-merge) performance patches for colocated SGLang.

Slow sync is the stable default: LoRA deltas go trainer GPU -> CUDA-IPC
pickle -> HTTP ``load_lora_adapter_from_tensors``. The transfer itself is
cheap (IPC handles, not bytes); per-step overhead comes from host-side work
around it. This module trims that overhead without changing semantics:

1. Coalesce ``empty_cache()`` during LoRA collection. Vendored
   ``layered_summon_lora_params`` calls ``empty_cache()`` after every layer
   wrapper (~40-80 CUDA syncs per step for MoE). We suppress those and run a
   single ``empty_cache()`` at the end.
2. Cache the serialized PEFT config JSON in ``wrap_lora_params``. The config
   never changes across steps; only tensors do.
3. Skip the ``GET v1/models`` pre-check after the first update. The adapter
   name is constant, so after the first step we know it exists and go
   straight to unload+load, saving one HTTP round trip per step.

All patches are runtime monkey-patches (same pattern as the other modules in
this package), so verify scripts that mount local ``src`` over the baked
image pick them up without an image rebuild. Set ``GRPO_SLOW_SYNC_PERF=0``
to disable.
"""

from __future__ import annotations

import contextlib
import logging
import os

logger = logging.getLogger(__name__)

_INSTALLED = False


def _enabled() -> bool:
    return os.environ.get("GRPO_SLOW_SYNC_PERF", "1").lower().strip() not in (
        "0",
        "false",
        "no",
    )


@contextlib.contextmanager
def _coalesced_empty_cache():
    """Suppress per-layer empty_cache(); run once on exit."""
    try:
        from verl.utils.device import get_torch_device
    except Exception:
        yield
        return
    try:
        mod = get_torch_device()
    except Exception:
        yield
        return
    orig = getattr(mod, "empty_cache", None)
    if not callable(orig):
        yield
        return
    state = {"depth": 0}

    def _suppressed(*args, **kwargs):
        state["depth"] += 1

    mod.empty_cache = _suppressed
    try:
        yield
    finally:
        mod.empty_cache = orig
        if state["depth"]:
            try:
                orig()
            except Exception:
                pass


def _patch_empty_cache_coalescing() -> None:
    import verl.utils.fsdp_utils as fsdp_utils

    for fn_name in ("layered_summon_lora_params", "collect_lora_params"):
        orig = getattr(fsdp_utils, fn_name, None)
        if orig is None or getattr(orig, "_grpo_coalesced", False):
            continue

        def _wrapped(*args, _orig=orig, **kwargs):
            with _coalesced_empty_cache():
                return _orig(*args, **kwargs)

        _wrapped._grpo_coalesced = True  # type: ignore[attr-defined]
        try:
            _wrapped.__name__ = getattr(orig, "__name__", fn_name)
        except Exception:
            pass
        setattr(fsdp_utils, fn_name, _wrapped)
        # fsdp_workers holds its own `from ... import` references; patch those too.
        try:
            import verl.workers.fsdp_workers as fsdp_workers

            if getattr(fsdp_workers, fn_name, None) is orig:
                setattr(fsdp_workers, fn_name, _wrapped)
        except Exception:
            pass
    logger.info("slow_sync: coalesced empty_cache during LoRA collection")


def _patch_peft_config_cache() -> None:
    from verl.workers.rollout.sglang_rollout.sglang_rollout import ServerAdapter

    orig = getattr(ServerAdapter, "wrap_lora_params", None)
    if orig is None or getattr(orig, "_grpo_cfg_cached", False):
        return

    cache: dict[int, tuple[object, dict]] = {}

    def _wrapped(self, peft_config, weights):
        key = id(peft_config)
        hit = cache.get(key)
        if hit is not None and hit[0] is peft_config:
            from sglang.srt.utils import MultiprocessingSerializer
            from sglang.srt.weight_sync.utils import (
                _preprocess_tensor_for_update_weights,
            )

            processed = {
                name: _preprocess_tensor_for_update_weights(tensor.detach())
                for name, tensor in weights
            }
            serialized = MultiprocessingSerializer.serialize(processed, output_str=True)
            import sglang as _sglang
            from packaging import version as _version

            if _version.parse(_sglang.__version__) >= _version.parse("0.5.12"):
                serialized_named = serialized
            else:
                infer_tp = self.device_mesh["infer_tp"].mesh.size()[0]
                serialized_named = [serialized for _ in range(infer_tp)]
            return hit[1], serialized_named
        result = orig(self, peft_config, weights)
        try:
            cache[key] = (peft_config, result[0])
            while len(cache) > 4:
                oldest = next(iter(cache))
                if oldest == key:
                    break
                cache.pop(oldest, None)
        except Exception:
            pass
        return result

    _wrapped._grpo_cfg_cached = True  # type: ignore[attr-defined]
    ServerAdapter.wrap_lora_params = _wrapped
    logger.info("slow_sync: cached PEFT config JSON in wrap_lora_params")


def _patch_available_models_cache() -> None:
    from verl.workers.rollout.sglang_rollout.http_server_engine import (
        AsyncHttpServerAdapter,
    )
    from verl.workers.rollout.sglang_rollout.utils import SGLANG_LORA_NAME

    orig = getattr(AsyncHttpServerAdapter, "available_models", None)
    if orig is None or getattr(orig, "_grpo_cached", False):
        return

    async def _wrapped(self):
        seen = getattr(self, "_grpo_lora_seen", False)
        if seen:
            return {"data": [{"id": SGLANG_LORA_NAME}]}
        result = await orig(self)
        try:
            data = result.get("data", []) if isinstance(result, dict) else []
            if any(item.get("id") == SGLANG_LORA_NAME for item in data):
                self._grpo_lora_seen = True
        except Exception:
            pass
        # Mark seen after the first successful update cycle regardless: the
        # very next update_weights call registers the adapter, so all later
        # pre-checks can skip the GET. Only skip when an update has happened.
        return result

    _wrapped._grpo_cached = True  # type: ignore[attr-defined]
    AsyncHttpServerAdapter.available_models = _wrapped

    # Mark the adapter as seen right after a successful tensor load, so later
    # steps skip the GET pre-check.
    orig_load = getattr(AsyncHttpServerAdapter, "load_lora_adapter_from_tensor", None)
    if orig_load is not None and not getattr(orig_load, "_grpo_mark", False):

        async def _load_wrapped(self, req):
            result = await orig_load(self, req)
            try:
                self._grpo_lora_seen = True
            except Exception:
                pass
            return result

        _load_wrapped._grpo_mark = True  # type: ignore[attr-defined]
        AsyncHttpServerAdapter.load_lora_adapter_from_tensor = _load_wrapped
    logger.info("slow_sync: cached available_models pre-check after first load")


def apply_slow_sync_patches() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    if not _enabled():
        logger.info("slow_sync: disabled via GRPO_SLOW_SYNC_PERF=0")
        return
    try:
        _patch_empty_cache_coalescing()
    except Exception as exc:
        logger.warning("slow_sync: empty_cache patch skipped: %s", exc)
    try:
        _patch_peft_config_cache()
    except Exception as exc:
        logger.warning("slow_sync: config-cache patch skipped: %s", exc)
    try:
        _patch_available_models_cache()
    except Exception as exc:
        logger.warning("slow_sync: available_models patch skipped: %s", exc)
    _INSTALLED = True
