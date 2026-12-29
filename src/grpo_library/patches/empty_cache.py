"""One cleanup round in the FSDP worker's ``aggressive_empty_cache`` instead of up to three.

verl's ``aggressive_empty_cache`` (``verl/utils/memory_utils.py``) loops
``gc.collect(); empty_cache(); synchronize()`` and retries while an attempt freed
>= 1 GiB of *reserved* memory. At ``rollout_mode`` entry the first attempt always
returns the trainer's ~21 GiB cache, so a second full ``gc.collect()`` always
follows; it collects a few thousand objects, frees no GPU memory and costs
0.45-0.65 s per call (dense Qwen3-8B, 8 ranks, 2026-09-30). With one round the
cache is still emptied and the full collection still runs once.

Only the ``verl.workers.fsdp_workers`` binding is changed (``rollout_mode`` and
checkpoint load). ``GRPO_EMPTY_CACHE_RETRIES=<n>`` sets the rounds (default 1;
``3`` is verl's behaviour).
"""

from __future__ import annotations

import functools
import os


def _retries() -> int:
    try:
        return max(1, int(os.environ.get("GRPO_EMPTY_CACHE_RETRIES", "1")))
    except ValueError:
        return 1


def install_single_round_empty_cache() -> None:
    try:
        import verl.workers.fsdp_workers as fsdp_workers
    except Exception:
        return
    orig = getattr(fsdp_workers, "aggressive_empty_cache", None)
    if orig is None or getattr(orig, "_grpo_single_round", False):
        return

    @functools.wraps(orig)
    def aggressive_empty_cache(force_sync: bool = True, max_retries: int | None = None) -> None:
        return orig(
            force_sync=force_sync, max_retries=_retries() if max_retries is None else max_retries
        )

    aggressive_empty_cache._grpo_single_round = True  # type: ignore[attr-defined]
    fsdp_workers.aggressive_empty_cache = aggressive_empty_cache
