"""Patch SGLang rollout sleep/release to drain requests before memory release."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_SLEEP_FLUSH_TIMEOUT_S = float(os.environ.get("GRPO_SLEEP_FLUSH_TIMEOUT_S", "120"))


def _lora_as_adapter(model_config) -> bool:
    lora = getattr(model_config, "lora", None) or {}
    if isinstance(lora, dict):
        merge = lora.get("merge", False)
        rank = lora.get("rank", 0)
    else:
        merge = getattr(lora, "merge", False)
        rank = getattr(lora, "rank", 0)
    lora_rank = int(getattr(model_config, "lora_rank", 0) or 0)
    return (lora_rank > 0 or int(rank or 0) > 0) and not bool(merge)


def _release_tags(model_config) -> list[str]:
    if _lora_as_adapter(model_config):
        return ["kv_cache"]
    return ["kv_cache", "weights"]


async def _flush_before_release(tokenizer_manager, *, label: str) -> None:
    try:
        result = await tokenizer_manager.flush_cache(timeout_s=_SLEEP_FLUSH_TIMEOUT_S)
        if isinstance(result, tuple):
            result = result[0]
        if hasattr(result, "success") and not result.success:
            logger.warning(
                "%s flush_cache did not complete before release: %s",
                label,
                getattr(result, "message", result),
            )
    except Exception as exc:
        logger.warning("%s flush_cache before release failed: %s", label, exc)


def install_sglang_sleep_patches() -> None:
    from sglang.srt.managers.io_struct import (
        ReleaseMemoryOccupationReqInput,
        ResumeMemoryOccupationReqInput,
    )
    from verl.workers.rollout.sglang_rollout.async_sglang_server import SGLangHttpServer
    from verl.workers.rollout.sglang_rollout.sglang_rollout import ServerAdapter

    if getattr(SGLangHttpServer, "_grpo_sleep_patch_installed", False):
        return

    original_server_sleep = SGLangHttpServer.sleep
    original_server_wake_up = SGLangHttpServer.wake_up

    async def sleep(self):
        if self.node_rank != 0 or not self.config.free_cache_engine:
            return
        await _flush_before_release(self.tokenizer_manager, label="SGLangHttpServer.sleep")
        tags = _release_tags(self.model_config)
        obj = ReleaseMemoryOccupationReqInput(tags=tags)
        await self.tokenizer_manager.release_memory_occupation(obj, None)

    async def wake_up(self):
        if self.node_rank != 0:
            return
        from verl.workers.rollout.replica import RolloutMode

        if self.rollout_mode == RolloutMode.HYBRID:
            raise ValueError(f"wake_up not support rollout_mode {self.rollout_mode}")
        tags = _release_tags(self.model_config)
        obj = ResumeMemoryOccupationReqInput(tags=tags)
        await self.tokenizer_manager.resume_memory_occupation(obj, None)
        await self.tokenizer_manager.flush_cache()

    original_adapter_release = ServerAdapter.release
    original_adapter_resume = ServerAdapter.resume

    async def release(self):
        await self._init_server_adapter()
        if self.device_mesh["infer_tp"].get_local_rank() != 0:
            return
        if self.config.free_cache_engine and self._engine is not None:
            await self._engine.flush_cache()
            if self.sleep_level == 1:
                tags = ["kv_cache"]
            else:
                tags = ["kv_cache", "weights"]
            await self._engine.release_memory_occupation(tags=tags)

    async def resume(self, tags: list[str]):
        await self._init_server_adapter()
        if self.device_mesh["infer_tp"].get_local_rank() != 0:
            return
        if self.config.free_cache_engine and self._engine is not None:
            if self.sleep_level == 1:
                tags = [tag for tag in tags if tag != "weights"]
            if tags:
                await self._engine.resume_memory_occupation(tags=tags)

    SGLangHttpServer.sleep = sleep
    SGLangHttpServer.wake_up = wake_up
    ServerAdapter.release = release
    ServerAdapter.resume = resume
    SGLangHttpServer._grpo_sleep_patch_installed = True
    SGLangHttpServer._grpo_original_sleep = original_server_sleep
    SGLangHttpServer._grpo_original_wake_up = original_server_wake_up
    ServerAdapter._grpo_original_release = original_adapter_release
    ServerAdapter._grpo_original_resume = original_adapter_resume
    logger.info(
        "Installed SGLang sleep patches (flush timeout=%ss, adapter-aware tags)",
        _SLEEP_FLUSH_TIMEOUT_S,
    )
