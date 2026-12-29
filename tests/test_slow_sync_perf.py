"""Unit tests for slow-sync perf patches (CPU-only, verl stubbed)."""

import asyncio
import sys
import types


def _stub_verl_device(empty_cache):
    for name in ("verl", "verl.utils", "verl.utils.device"):
        sys.modules.pop(name, None)
    verl = types.ModuleType("verl")
    utils = types.ModuleType("verl.utils")
    device = types.ModuleType("verl.utils.device")
    mod = types.SimpleNamespace(empty_cache=empty_cache)
    device.get_torch_device = lambda: mod
    verl.utils = utils
    utils.device = device
    sys.modules["verl"] = verl
    sys.modules["verl.utils"] = utils
    sys.modules["verl.utils.device"] = device
    return mod


def _load_slow_sync():
    for name in list(sys.modules):
        if name == "grpo_library.patches.slow_sync":
            del sys.modules[name]
    import grpo_library.patches.slow_sync as slow_sync

    slow_sync._INSTALLED = False
    return slow_sync


def test_empty_cache_coalesced(monkeypatch):
    calls = []
    _stub_verl_device(lambda: calls.append(1))
    slow_sync = _load_slow_sync()
    with slow_sync._coalesced_empty_cache():
        from verl.utils.device import get_torch_device

        get_torch_device().empty_cache()
        get_torch_device().empty_cache()
        assert calls == []
    assert calls == [1]


def test_empty_cache_disabled_via_env(monkeypatch):
    monkeypatch.setenv("GRPO_SLOW_SYNC_PERF", "0")
    slow_sync = _load_slow_sync()
    assert slow_sync._enabled() is False
    slow_sync.apply_slow_sync_patches()
    assert slow_sync._INSTALLED is False


def test_available_models_cached_after_load(monkeypatch):
    _stub_verl_device(lambda: None)
    for name in (
        "verl.workers",
        "verl.workers.rollout",
        "verl.workers.rollout.sglang_rollout",
        "verl.workers.rollout.sglang_rollout.http_server_engine",
        "verl.workers.rollout.sglang_rollout.utils",
        "verl.workers.rollout.sglang_rollout.sglang_rollout",
        "verl.utils.fsdp_utils",
    ):
        sys.modules.pop(name, None)

    get_calls = []

    class FakeEngine:
        async def available_models(self):
            get_calls.append(1)
            return {"data": []}

        async def load_lora_adapter_from_tensor(self, req):
            return {"success": True}

    workers = types.ModuleType("verl.workers")
    rollout = types.ModuleType("verl.workers.rollout")
    sr = types.ModuleType("verl.workers.rollout.sglang_rollout")
    http_mod = types.ModuleType("verl.workers.rollout.sglang_rollout.http_server_engine")
    http_mod.AsyncHttpServerAdapter = FakeEngine
    utils_mod = types.ModuleType("verl.workers.rollout.sglang_rollout.utils")
    utils_mod.SGLANG_LORA_NAME = "verl_actor_lora_name"
    fsdp_utils = types.ModuleType("verl.utils.fsdp_utils")
    fsdp_utils.layered_summon_lora_params = lambda *a, **k: {}
    fsdp_utils.collect_lora_params = lambda *a, **k: {}
    sys.modules["verl.workers"] = workers
    sys.modules["verl.workers.rollout"] = rollout
    sys.modules["verl.workers.rollout.sglang_rollout"] = sr
    sys.modules["verl.workers.rollout.sglang_rollout.http_server_engine"] = http_mod
    sys.modules["verl.workers.rollout.sglang_rollout.utils"] = utils_mod
    sys.modules["verl.utils.fsdp_utils"] = fsdp_utils

    class FakeAdapter:
        def wrap_lora_params(self, peft_config, weights):
            return ({"r": 1}, "tensors")

    rollout_mod = types.ModuleType("verl.workers.rollout.sglang_rollout.sglang_rollout")
    rollout_mod.ServerAdapter = FakeAdapter
    sys.modules["verl.workers.rollout.sglang_rollout.sglang_rollout"] = rollout_mod

    monkeypatch.delenv("GRPO_SLOW_SYNC_PERF", raising=False)
    slow_sync = _load_slow_sync()
    slow_sync.apply_slow_sync_patches()

    eng = FakeEngine()
    assert asyncio.run(eng.available_models()) == {"data": []}
    assert get_calls == [1]
    asyncio.run(eng.load_lora_adapter_from_tensor(object()))
    assert asyncio.run(eng.available_models()) == {"data": [{"id": "verl_actor_lora_name"}]}
    assert get_calls == [1]
