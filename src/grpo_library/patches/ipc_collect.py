"""Stop the per-step GPU leak of CUDA-IPC-shared LoRA sync tensors.

Slow (no-merge) LoRA sync ships the adapter to SGLang as CUDA IPC handles
(``ServerAdapter.wrap_lora_params`` -> ``MultiprocessingSerializer``): ONE
serialized payload that every SGLang TP rank deserializes. PyTorch's CUDA IPC
refcount (torch/csrc/CudaIPCTypes.cpp, StorageSharing.cpp) sets a per-share
counter to 1 when the producer shares a storage and each consumer decrements it
by 1 when its rebuilt storage dies. With K = TP consumers of one share the
counter ends at 1 - K; the producer reads it as ``uint64`` and only frees a
block whose counter is 0, so the block stays in the IPC "limbo" forever --
``torch.cuda.ipc_collect()`` (and the allocator's pre-OOM callback) cannot free
it. Measured, Qwen3-8B TP4 LoRA r32 (payload 2.50 GiB: full embed/lm_head +
LoRA): +2.50 GiB allocated per step on infer-TP rank 0 (ranks 0 and 4), flat
elsewhere. Reproduced standalone: 1 consumer -> freed; 4 consumers of one
payload -> counter -3, never freed; see ``docs/patches.md``.
(verl/SGLang's full-weight bucket path serializes per rank, 1 consumer each,
and is not affected.)

Fix (producer side, no SGLang change): while ``wrap_lora_params`` serializes,
record each share's ref-counter (shm file handle, slot). After
``ServerAdapter.update_weights`` returns, a counter that reads exactly 1 - K
means all K consumers have released it; it is set to 0 and
``torch.cuda.ipc_collect()`` frees the block. Anything else (a consumer still
holding it, unexpected value, missing file) is left untouched and retried on the
next update, so the patch can only ever free memory whose consumers have all
released -- never earlier than a correct refcount would. The counter-file layout
(64-byte RefcountedMapAllocator header + int64 slots) is validated at capture
time (fresh share must read 1); on mismatch the patch disables itself.
Disable with ``GRPO_IPC_COLLECT=0``.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import mmap
import os
import struct

logger = logging.getLogger(__name__)

_INSTALLED = False
_HDR = 64  # at::RefcountedMapAllocator data offset (map_alloc_alignment)
_LOG_FIRST = 3
_STATE: dict = {"pending": [], "capture": None, "disabled": False, "calls": 0}


def _enabled() -> bool:
    return os.environ.get("GRPO_IPC_COLLECT", "1").lower().strip() not in ("0", "false", "no")


def _counter(handle: bytes, slot: int, new: int | None = None) -> int | None:
    """Read (and optionally write) one int64 CUDA-IPC ref counter; None if unavailable."""
    try:
        name = handle.decode() if isinstance(handle, (bytes, bytearray)) else str(handle)
        fd = os.open("/dev/shm/" + name.lstrip("/"), os.O_RDWR)
    except (OSError, UnicodeDecodeError):
        return None
    try:
        m = mmap.mmap(fd, 0)
    except (OSError, ValueError):
        return None
    finally:
        os.close(fd)
    try:
        pos = _HDR + int(slot) * 8
        if pos + 8 > len(m):
            return None
        val = struct.unpack_from("<q", m, pos)[0]
        if new is not None:
            struct.pack_into("<q", m, pos, int(new))
        return val
    finally:
        m.close()


def _release_ready(k_by_rec: list) -> tuple[int, list]:
    """Zero counters whose K consumers all released. Returns (#zeroed, still pending)."""
    zeroed, keep = 0, []
    for handle, slot, k in k_by_rec:
        val = _counter(handle, slot)
        if val is None:
            continue  # counter file gone -> producer side already cleaned up
        if val == 1 - k:
            _counter(handle, slot, 0)
            zeroed += 1
        elif 1 - k < val <= 1:
            keep.append((handle, slot, k))  # a consumer still holds it; retry later
        else:
            logger.warning("ipc_collect: unexpected IPC counter %s (K=%d); leaving it", val, k)
    return zeroed, keep


def _install_capture(ServerAdapter) -> None:
    import torch

    orig_wrap = ServerAdapter.wrap_lora_params
    if getattr(orig_wrap, "_grpo_ipc_capture", False):
        return
    orig_share = torch.UntypedStorage._share_cuda_

    def _share_capture(self, *args, **kwargs):
        out = orig_share(self, *args, **kwargs)
        rec = _STATE["capture"]
        if rec is not None and out[4] is not None:
            rec.append((out[4], int(out[5])))
        return out

    @functools.wraps(orig_wrap)
    def wrap_lora_params(self, peft_config, weights):
        if _STATE["disabled"]:
            return orig_wrap(self, peft_config, weights)
        captured: list = []
        _STATE["capture"] = captured
        torch.UntypedStorage._share_cuda_ = _share_capture
        try:
            out = orig_wrap(self, peft_config, weights)
        finally:
            torch.UntypedStorage._share_cuda_ = orig_share
            _STATE["capture"] = None
        try:
            k = int(self.device_mesh["infer_tp"].mesh.size()[0])
        except Exception:
            k = 0
        if k > 1 and captured:
            fresh = [_counter(h, s) for h, s in captured]
            if all(v == 1 for v in fresh):
                _STATE["pending"].extend((h, s, k) for h, s in captured)
            else:
                _STATE["disabled"] = True
                logger.warning(
                    "ipc_collect: IPC ref-counter layout not as expected (%s); disabled",
                    sorted({v for v in fresh})[:4],
                )
        return out

    wrap_lora_params._grpo_ipc_capture = True  # type: ignore[attr-defined]
    ServerAdapter.wrap_lora_params = wrap_lora_params


def install_ipc_collect() -> None:
    global _INSTALLED
    if _INSTALLED or not _enabled():
        return
    try:
        import torch
        from verl.workers.rollout.sglang_rollout.sglang_rollout import ServerAdapter
    except ImportError:
        return
    if not hasattr(torch.UntypedStorage, "_share_cuda_"):
        return
    orig = ServerAdapter.update_weights
    if getattr(orig, "_grpo_ipc_collect", False):
        _INSTALLED = True
        return
    _install_capture(ServerAdapter)

    @functools.wraps(orig)
    async def update_weights(self, *args, **kwargs):
        out = await orig(self, *args, **kwargs)
        if not _STATE["pending"] or not torch.cuda.is_available():
            return out
        _STATE["calls"] += 1
        before = torch.cuda.memory_allocated()
        n_zeroed = 0
        # The HTTP load returns once TP rank 0 is done; give the other TP ranks a
        # moment to drop their rebuilt storages. Leftovers are retried next step.
        for _ in range(40):
            z, _STATE["pending"] = _release_ready(_STATE["pending"])
            n_zeroed += z
            if not _STATE["pending"]:
                break
            await asyncio.sleep(0.05)
        torch.cuda.ipc_collect()
        if _STATE["calls"] <= _LOG_FIRST or _STATE["pending"]:
            freed = (before - torch.cuda.memory_allocated()) / 1024**3
            print(
                f"[grpo] ipc_collect: update_weights#{_STATE['calls']} released {n_zeroed} "
                f"IPC-shared LoRA tensors, {freed:.2f} GiB; {len(_STATE['pending'])} still held",
                flush=True,
            )
        return out

    update_weights._grpo_ipc_collect = True  # type: ignore[attr-defined]
    ServerAdapter.update_weights = update_weights
    _INSTALLED = True
    logger.info("ipc_collect: releasing multi-consumer CUDA-IPC LoRA sync tensors")
