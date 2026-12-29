"""Compatibility patches for transformers>=5.16 heterogeneous configs.

transformers 5.16 models heterogeneous decoders (e.g. Gemma 4, whose layers
vary in ``num_key_value_heads``) as per-layer attributes. Global reads such
as ``config.text_config.num_key_value_heads`` then raise
``AmbiguousGlobalPerLayerAttributeError``. Vendored verl reads those globals
in ``apply_monkey_patch`` purely for ulysses-SP divisibility asserts (our MoE
configs use ``ulysses_sequence_parallel_size=1``, so any consistent value
passes). This module enables transformers' own escape hatch
(``allow_global_per_layer_attribute_access``) on the actor config before the
monkey patch runs. No-op on older transformers.
"""

from __future__ import annotations

import functools
import logging

logger = logging.getLogger(__name__)

_INSTALLED = False


def _allow_hetero_globals(config: object, _seen: set[int] | None = None) -> None:
    if config is None:
        return
    if _seen is None:
        _seen = set()
    try:
        if id(config) in _seen:
            return
        _seen.add(id(config))
    except Exception:
        return
    try:
        if hasattr(config, "allow_global_per_layer_attribute_access"):
            config.allow_global_per_layer_attribute_access = True  # type: ignore[attr-defined]
    except Exception:
        pass
    for sub in ("text_config", "vision_config", "thinker_config", "audio_config"):
        try:
            sub_config = getattr(config, sub, None)
        except Exception:
            continue
        if sub_config is not None and not isinstance(sub_config, (str, int, float, bool)):
            _allow_hetero_globals(sub_config, _seen)


def _force_grouped_mm_experts(config: object, _seen: set[int] | None = None) -> str | None:
    """Set grouped_mm expert dispatch on config + nested configs.

    Microbenchmark (H100, 2048 tokens): eager fwd+bwd 595ms -> grouped_mm
    3.6ms per Qwen3.5 MoE layer (163x); Gemma4 285ms -> 4.4ms (64x).
    Returns the effective impl name for logging.
    """
    if config is None:
        return None
    if _seen is None:
        _seen = set()
    try:
        if id(config) in _seen:
            return getattr(config, "_experts_implementation", None)
        _seen.add(id(config))
    except Exception:
        return None
    try:
        if getattr(config, "_experts_implementation", None) in (None, "eager"):
            config._experts_implementation = "grouped_mm"  # type: ignore[attr-defined]
    except Exception:
        pass
    for sub in ("text_config", "vision_config", "thinker_config", "audio_config"):
        try:
            sub_config = getattr(config, sub, None)
        except Exception:
            continue
        if sub_config is not None and not isinstance(sub_config, (str, int, float, bool)):
            _force_grouped_mm_experts(sub_config, _seen)
    try:
        return getattr(config, "_experts_implementation", None)
    except Exception:
        return None


def _probe_gdn_impl() -> str:
    """Report which GatedDeltaNet kernel HF linear attention will use."""
    try:
        import importlib

        fla = importlib.import_module("fla")
        mod = fla
        for part in ["ops", "gated_delta_rule"]:
            mod = getattr(mod, part)
        if callable(getattr(mod, "chunk_gated_delta_rule", None)):
            return "fla-fused"
        return "fla-importable-no-chunk-fn"
    except Exception as exc:
        return f"torch-fallback({type(exc).__name__})"


def _patch_ulysses_hetero() -> None:
    import verl.models.transformers.monkey_patch as monkey_patch

    orig = getattr(monkey_patch, "apply_monkey_patch", None)
    if orig is None or getattr(orig, "_grpo_hetero_ok", False):
        return

    @functools.wraps(orig)
    def _wrapped(model, *args, **kwargs):
        _allow_hetero_globals(getattr(model, "config", None))
        try:
            cfg = getattr(model, "config", None)
            impl = _force_grouped_mm_experts(cfg)
            name = getattr(getattr(model, "config", None), "model_type", "?")
            print(
                f"[grpo-transformers-compat] model_type={name} _experts_implementation={impl} gdn={_probe_gdn_impl()}",
                flush=True,
            )
        except Exception:
            pass
        return orig(model, *args, **kwargs)

    _wrapped._grpo_hetero_ok = True  # type: ignore[attr-defined]
    monkey_patch.apply_monkey_patch = _wrapped
    # fsdp_workers holds its own `from ... import` reference; patch it too.
    try:
        import verl.workers.fsdp_workers as fsdp_workers

        if getattr(fsdp_workers, "apply_monkey_patch", None) is orig:
            fsdp_workers.apply_monkey_patch = _wrapped
    except Exception:
        pass
    logger.info("transformers_compat: enabled hetero global-attr access for monkey patch")


def apply_transformers_compat_patches() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        _patch_ulysses_hetero()
    except Exception as exc:
        logger.warning("transformers_compat: patch skipped: %s", exc)
    _INSTALLED = True
