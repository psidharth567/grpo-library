"""Phase timing for slow-sync (no-merge) update_weights. Opt-in only.

Enable with ``GRPO_PROFILE_UPDATE_WEIGHTS=1``. Times each sub-phase of
``ServerAdapter.update_weights`` on the trainer side and prints one compact
line per step::

    [grpo-uw-profile] step=2 avail=0.00s unload=0.31s collect=1.21s
        wrap=2.03s (tensors=23411 cpu=3512MB payload=900MB)
        post=2.88s flush=0.12s total=6.95s

- ``collect``: drain the per-tensor generator (lazy H2D re-upload +
  counting). The eager FSDP layered summon runs earlier in rollout_mode
  and is timed separately (see below).
- ``wrap``: per-tensor preprocess + ForkingPickler/base64 serialize.
- ``post``: HTTP POST of the tensor payload; includes the SGLang-side
  deserialize + adapter apply (awaited server-side).
- ``cpu``: bytes of CPU tensor data collected; ``payload``: serialized
  bytes actually sent; ``kinds`` breaks tensors down by
  embed_lmhead / moe_expert / dense_lora.

Also times ``ActorRolloutRefWorker.rollout_mode``::

    [grpo-uw-profile] rollout_mode=5.21s (summon=3.88s tensors=976)

- ``summon``: the eager ``collect_lora_params`` FSDP all-gather + D2H,
  which runs before ServerAdapter.update_weights is called.

With ``lora.sync_mode: fast`` the installed fast path is wrapped (timed), not
replaced, and prints its own ``mode=fast materialize/pack/post/flush`` line.

Semantics are unchanged; the wrapper replays exactly the original request
sequence and delegates to the original on any non-LoRA path. The whole
repo dir is mounted into the container, so no image rebuild is needed.
"""

from __future__ import annotations

import logging
import os
import time

logger = logging.getLogger(__name__)

_INSTALLED = False


def _enabled() -> bool:
    return os.environ.get("GRPO_PROFILE_UPDATE_WEIGHTS", "0").lower().strip() in (
        "1",
        "true",
        "yes",
    )


def _sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _is_fast_sync(server_adapter) -> bool:
    try:
        from grpo_library.patches.gemma4_fast_sync import get_sync_mode

        return get_sync_mode(server_adapter.model_config) == "fast"
    except Exception:
        return False


async def _profile_fast(orig_update, self, weights, global_steps, kwargs):
    """Fast (CUDA-IPC in-place) sync: wrap it and report its own phase breakdown::

        [grpo-uw-profile] step=3 mode=fast materialize=0.05s pack=0.02s post=0.41s
            (server transfer=0.1ms materialize=180.2ms) flush=0.01s total=0.52s (tensors=... MB=...)

    The first update (and any fallback / parity reload) goes through the slow path
    inside the fast wrapper; ``mode`` says so and ``slow`` is its duration.
    """
    from grpo_library.patches.gemma4_fast_sync import LAST_FAST_SYNC_PROFILE as prof

    prof.clear()
    _sync()
    t0 = time.perf_counter()
    out = await orig_update(self, weights, global_steps=global_steps, **kwargs)
    _sync()
    total = time.perf_counter() - t0
    global_steps = prof.get("step", global_steps)
    f = lambda k: float(prof.get(k) or 0.0)  # noqa: E731
    print(
        "[grpo-uw-profile] step=%s mode=%s materialize=%.2fs pack=%.2fs post=%.2fs "
        "(server transfer=%.1fms materialize=%.1fms) flush=%.2fs slow=%.2fs total=%.2fs "
        "(tensors=%s MB=%.0f)"
        % (
            global_steps,
            prof.get("mode", "?"),
            f("materialize"),
            f("pack"),
            f("post"),
            f("transfer_ms"),
            f("materialize_ms"),
            f("flush"),
            f("slow"),
            total,
            prof.get("tensors", "-"),
            f("bytes") / 1e6,
        ),
        flush=True,
    )
    return out


def apply_update_weights_profiling() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    if not _enabled():
        return
    try:
        from verl.workers.rollout.sglang_rollout.sglang_rollout import ServerAdapter
        from verl.workers.rollout.sglang_rollout.utils import SGLANG_LORA_NAME

        orig_update = ServerAdapter.update_weights
        if getattr(orig_update, "_grpo_uw_profiled", False):
            return

        async def _update_wrapped(self, weights, global_steps=None, **kwargs):
            peft_config = kwargs.get("peft_config")
            base_sync_done = kwargs.get("base_sync_done", False)
            if (
                self.device_mesh["infer_tp"].get_local_rank() != 0
                or not peft_config
                or not base_sync_done
            ):
                return await orig_update(self, weights, global_steps=global_steps, **kwargs)
            if _is_fast_sync(self):
                # lora.sync_mode=fast: time the installed fast path, never replace it.
                return await _profile_fast(orig_update, self, weights, global_steps, kwargs)
            stats: dict = {}
            t0 = time.perf_counter()
            models_result = await self._engine.available_models()
            stats["avail"] = time.perf_counter() - t0
            exists = any(
                item.get("id") == SGLANG_LORA_NAME for item in models_result.get("data", [])
            )
            if exists:
                t0 = time.perf_counter()
                await self._engine.unload_lora_adapter(SGLANG_LORA_NAME)
                stats["unload"] = time.perf_counter() - t0
            else:
                stats["unload"] = 0.0

            count = {"n": 0, "bytes": 0, "by_kind": {}}

            def _kind(name: str) -> str:
                if "embed_tokens_per_layer" in name and "lora_" in name:
                    return "per_layer_embed"  # Gemma4 per-layer input table
                if "lora_embedding_" in name or (
                    ("embed_tokens" in name or "lm_head" in name) and "lora_" in name
                ):
                    return "embed_lmhead"
                if "expert" in name or ".w1." in name or ".w2." in name or ".w3." in name:
                    return "moe_expert"
                if "lora_" in name:
                    return "dense_lora"
                return "other"

            def _counting(gen):
                for name, tensor in gen:
                    count["n"] += 1
                    try:
                        nbytes = int(tensor.nelement()) * int(tensor.element_size())
                        count["bytes"] += nbytes
                        kind = _kind(name)
                        entry = count["by_kind"].get(kind, [0, 0])
                        entry[0] += 1
                        entry[1] += nbytes
                        count["by_kind"][kind] = entry
                    except Exception:
                        pass
                    yield name, tensor

            t0 = time.perf_counter()
            _sync()
            drained = list(_counting(weights))
            _sync()
            stats["collect"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            serialize_peft_config, serialize_named_tensors = self.wrap_lora_params(
                peft_config, iter(drained)
            )
            stats["wrap"] = time.perf_counter() - t0
            try:

                def _payload_len(obj) -> int:
                    if isinstance(obj, dict):
                        return sum(_payload_len(v) for v in obj.values())
                    if isinstance(obj, (list, tuple)):
                        return sum(_payload_len(v) for v in obj)
                    try:
                        return len(obj)
                    except Exception:
                        return 0

                stats["payload_mb"] = _payload_len(serialize_named_tensors) / 1e6
            except Exception:
                stats["payload_mb"] = -1.0
            stats["tensors"] = count["n"]
            stats["cpu_mb"] = count["bytes"] / 1e6

            from sglang.srt.managers.io_struct import LoadLoRAAdapterFromTensorsReqInput

            req = LoadLoRAAdapterFromTensorsReqInput(
                lora_name=SGLANG_LORA_NAME,
                config_dict=serialize_peft_config,
                serialized_tensors=serialize_named_tensors,
            )
            t0 = time.perf_counter()
            await self._engine.load_lora_adapter_from_tensor(req)
            stats["post"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            await self._engine.flush_cache()
            stats["flush"] = time.perf_counter() - t0
            if global_steps is not None:
                await self.server_actor.set_global_steps.remote(global_steps)
            total = sum(
                stats.get(k, 0.0) for k in ("avail", "unload", "collect", "wrap", "post", "flush")
            )
            print(
                "[grpo-uw-profile] step=%s avail=%.2fs unload=%.2fs "
                "collect=%.2fs wrap=%.2fs (tensors=%d cpu=%.0fMB payload=%.0fMB) "
                "post=%.2fs flush=%.2fs total=%.2fs"
                % (
                    global_steps,
                    stats.get("avail", 0),
                    stats.get("unload", 0),
                    stats.get("collect", 0),
                    stats.get("wrap", 0),
                    stats.get("tensors", -1),
                    stats.get("cpu_mb", -1),
                    stats.get("payload_mb", -1),
                    stats.get("post", 0),
                    stats.get("flush", 0),
                    total,
                ),
                flush=True,
            )
            try:
                kinds = " ".join(
                    f"{k}={v[0]}t/{v[1] / 1e6:.0f}MB" for k, v in sorted(count["by_kind"].items())
                )
                print(f"[grpo-uw-profile] kinds: {kinds}", flush=True)
            except Exception:
                pass
            return None

        _update_wrapped._grpo_uw_profiled = True  # type: ignore[attr-defined]
        ServerAdapter.update_weights = _update_wrapped
        logger.info("uw_profile: instrumented ServerAdapter.update_weights")
    except Exception as exc:
        logger.warning("uw_profile: install skipped: %s", exc)
        return
    try:
        _patch_rollout_mode()
    except Exception as exc:
        logger.warning("uw_profile: rollout_mode timing skipped: %s", exc)
    _INSTALLED = True


_LAST_COLLECT = {"secs": 0.0, "n": 0}


def _patch_rollout_mode() -> None:
    """Time ActorRolloutRefWorker.rollout_mode phases.

    The expensive FSDP layered summon (all-gather + D2H) runs here, before
    ServerAdapter.update_weights is ever called, so it is invisible to the
    update_weights wrapper. Reports::

        [grpo-uw-profile] rollout_mode=5.21s (summon=3.88s tensors=976)
    """
    import verl.utils.fsdp_utils as fsdp_utils

    orig_collect = getattr(fsdp_utils, "collect_lora_params", None)
    if orig_collect is not None and not getattr(orig_collect, "_grpo_uw_timed", False):

        def _collect_wrapped(*args, **kwargs):
            import time as _t

            t0 = _t.perf_counter()
            out = orig_collect(*args, **kwargs)
            try:
                _LAST_COLLECT["secs"] = _t.perf_counter() - t0
                _LAST_COLLECT["n"] = len(out) if hasattr(out, "__len__") else -1
            except Exception:
                pass
            return out

        _collect_wrapped._grpo_uw_timed = True  # type: ignore[attr-defined]
        fsdp_utils.collect_lora_params = _collect_wrapped
        try:
            import verl.workers.fsdp_workers as fsdp_workers

            if getattr(fsdp_workers, "collect_lora_params", None) is orig_collect:
                fsdp_workers.collect_lora_params = _collect_wrapped
        except Exception:
            pass

    from verl.workers.fsdp_workers import ActorRolloutRefWorker

    orig_mode = ActorRolloutRefWorker.rollout_mode
    if getattr(orig_mode, "_grpo_uw_timed", False):
        return

    async def _mode_wrapped(self):
        import time as _t

        _LAST_COLLECT["secs"] = 0.0
        t0 = _t.perf_counter()
        out = await orig_mode(self)
        total = _t.perf_counter() - t0
        print(
            "[grpo-uw-profile] rollout_mode=%.2fs (summon=%.2fs tensors=%d)"
            % (total, _LAST_COLLECT["secs"], _LAST_COLLECT["n"]),
            flush=True,
        )
        return out

    _mode_wrapped._grpo_uw_timed = True  # type: ignore[attr-defined]
    ActorRolloutRefWorker.rollout_mode = _mode_wrapped
    logger.info("uw_profile: instrumented rollout_mode")
