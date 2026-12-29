"""Per-step GPU memory accounting for the FSDP actor worker. Opt-in, debug only.

Enable with ``GRPO_MEM_DEBUG=1``. Wraps ``ActorRolloutRefWorker`` phase methods
(update_actor, compute_log_prob, compute_ref_log_prob, rollout_mode) and prints
current (not peak) allocated/reserved memory before and after each call::

    [grpo-mem] rank=0 call=3 update_actor before alloc=18.21 res=20.00 after alloc=20.70 ...

After every update_actor it also prints a census of live CUDA tensors reachable
from Python (gc), grouped by (dtype, shape), with the delta vs the previous step.

``GRPO_MEM_DEBUG_SNAPSHOT_STEPS=2,8`` additionally records the allocator history
from process start and dumps ``torch.cuda.memory._snapshot()`` pickles after the
listed update_actor calls into ``GRPO_MEM_DEBUG_DIR`` (default /tmp/grpo-mem).
Semantics of the wrapped methods are unchanged.
"""

from __future__ import annotations

import functools
import inspect
import logging
import os

logger = logging.getLogger(__name__)

_INSTALLED = False
_STATE: dict = {"calls": {}, "census": None}


def _enabled() -> bool:
    return os.environ.get("GRPO_MEM_DEBUG", "0").strip().lower() in ("1", "true", "yes")


def _rank() -> int:
    try:
        import torch.distributed as dist

        if dist.is_initialized():
            return dist.get_rank()
    except Exception:
        pass
    return int(os.environ.get("RANK", "0") or 0)


def _mem() -> str:
    import torch

    torch.cuda.synchronize()
    gib = 1024**3
    free, total = torch.cuda.mem_get_info()
    return "alloc=%.3f res=%.3f peak=%.3f dev_used=%.3f" % (
        torch.cuda.memory_allocated() / gib,
        torch.cuda.memory_reserved() / gib,
        torch.cuda.max_memory_allocated() / gib,
        (total - free) / gib,
    )


def _census() -> dict:
    import gc

    import torch

    out: dict = {}
    for obj in gc.get_objects():
        try:
            if not (isinstance(obj, torch.Tensor) and obj.is_cuda):
                continue
            t = obj
            key = (str(t.dtype), str(tuple(t.shape)), type(t).__name__)
            nbytes = int(t.untyped_storage().nbytes())
            ptr = int(t.untyped_storage().data_ptr())
        except Exception:
            continue
        n, b, ptrs = out.get(key, (0, 0, frozenset()))
        out[key] = (n + 1, b + nbytes, ptrs | {ptr})
    return {k: (n, b, len(p)) for k, (n, b, p) in out.items()}


def _print_census(tag: str) -> None:
    cur = _census()
    prev = _STATE["census"]
    total = sum(b for _, b, _ in cur.values()) / 1024**3
    count = sum(n for n, _, _ in cur.values())
    lines = [
        f"[grpo-mem] rank={_rank()} {tag} census: {count} tensors "
        f"{total:.3f} GiB (storage bytes, shared storages double-counted)"
    ]
    if prev is not None:
        deltas = []
        for k in set(cur) | set(prev):
            n1, b1, _ = cur.get(k, (0, 0, 0))
            n0, b0, _ = prev.get(k, (0, 0, 0))
            if n1 != n0 or b1 != b0:
                deltas.append((b1 - b0, n1 - n0, k))
        deltas.sort(key=lambda x: -abs(x[0]))
        for db, dn, k in deltas[:25]:
            lines.append(f"[grpo-mem]   delta {db / 1024**2:+10.1f} MiB {dn:+5d} x {k}")
    else:
        top = sorted(cur.items(), key=lambda kv: -kv[1][1])[:25]
        for k, (n, b, u) in top:
            lines.append(f"[grpo-mem]   top {b / 1024**2:10.1f} MiB {n:5d} x ({u} storages) {k}")
    _STATE["census"] = cur
    print("\n".join(lines), flush=True)


def _snapshot_steps() -> set[int]:
    raw = os.environ.get("GRPO_MEM_DEBUG_SNAPSHOT_STEPS", "").strip()
    return {int(x) for x in raw.split(",") if x.strip()}


def _maybe_snapshot(n: int) -> None:
    if n not in _snapshot_steps():
        return
    import pickle

    import torch

    d = os.environ.get("GRPO_MEM_DEBUG_DIR", "/tmp/grpo-mem")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"snap_rank{_rank()}_update{n}.pickle")
    with open(path, "wb") as f:
        pickle.dump(torch.cuda.memory._snapshot(), f)
    print(f"[grpo-mem] rank={_rank()} wrote {path}", flush=True)


def _wrap(cls, name: str) -> None:
    orig = getattr(cls, name, None)
    if orig is None or getattr(orig, "_grpo_mem_debug", False):
        return

    def _pre() -> tuple[int, str]:
        import torch

        n = _STATE["calls"].get(name, 0) + 1
        _STATE["calls"][name] = n
        if n == 1 and _snapshot_steps():
            torch.cuda.memory._record_memory_history(max_entries=200000)
        before = _mem()
        # Per-phase peak (note: this makes verl's perf/max_memory_* per-call, not cumulative).
        torch.cuda.reset_peak_memory_stats()
        return n, before

    def _post(n: int, before: str) -> None:
        if _rank() in (0, 4):
            print(
                f"[grpo-mem] rank={_rank()} call={n} {name} before {before} after {_mem()}",
                flush=True,
            )
        if name == "update_actor":
            try:
                if _rank() in (0, 1):
                    _print_census(f"after update_actor#{n}")
                _maybe_snapshot(n)
            except Exception as exc:  # debug aid must never kill training
                print(f"[grpo-mem] census/snapshot failed: {exc!r}", flush=True)

    if inspect.iscoroutinefunction(orig):

        @functools.wraps(orig)
        async def wrapped(self, *args, **kwargs):
            n, before = _pre()
            out = await orig(self, *args, **kwargs)
            _post(n, before)
            return out

    else:

        @functools.wraps(orig)
        def wrapped(self, *args, **kwargs):
            n, before = _pre()
            out = orig(self, *args, **kwargs)
            _post(n, before)
            return out

    wrapped._grpo_mem_debug = True  # type: ignore[attr-defined]
    setattr(cls, name, wrapped)


def _wrap_empty_cache() -> None:
    """Print memory after each ``aggressive_empty_cache`` in fsdp_workers (the last one
    in ``rollout_mode`` runs right before SGLang's kv_cache resume)."""
    import verl.workers.fsdp_workers as fsdp_workers

    orig = getattr(fsdp_workers, "aggressive_empty_cache", None)
    if orig is None or getattr(orig, "_grpo_mem_debug", False):
        return

    @functools.wraps(orig)
    def aggressive_empty_cache(*args, **kwargs):
        out = orig(*args, **kwargs)
        n = _STATE["calls"]["empty_cache"] = _STATE["calls"].get("empty_cache", 0) + 1
        if _rank() in (0, 4):
            print(f"[grpo-mem] rank={_rank()} empty_cache#{n} after {_mem()}", flush=True)
        return out

    aggressive_empty_cache._grpo_mem_debug = True  # type: ignore[attr-defined]
    fsdp_workers.aggressive_empty_cache = aggressive_empty_cache


def install_mem_debug() -> None:
    global _INSTALLED
    if _INSTALLED or not _enabled():
        return
    try:
        from verl.workers.fsdp_workers import ActorRolloutRefWorker

        for name in (
            "update_actor",
            "compute_log_prob",
            "compute_ref_log_prob",
            "rollout_mode",
            "trainer_mode",
        ):
            _wrap(ActorRolloutRefWorker, name)
        _wrap_empty_cache()
        _INSTALLED = True
        logger.warning("mem_debug: instrumented ActorRolloutRefWorker")
    except Exception as exc:
        logger.warning("mem_debug: install skipped: %s", exc)
