"""Fast (CUDA-IPC in-place) LoRA sync wrapper: payload contract, registration, profiler.

Host test with fake verl / sglang modules (no GPU):
- the fast payload is exactly the slow path's tensors (raw PEFT names, no trainer-side
  stacking: the SGLang receiver runs the same ``initialize_weights_from_tensors``
  normalization the slow path runs, so pre-stacking in_proj_qkvz / in_proj_ba / gate_up
  made it stack twice -> "in_proj_qkvz LoRA rank 128 exceeds buffer rank 32");
- the first (registration) update gets the drained tensors, not an exhausted generator;
- later updates go through ``_fast_update`` with the slow path's config dict;
- GRPO_PROFILE_UPDATE_WEIGHTS=1 wraps the fast path instead of replacing it.
"""

from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace

import pytest
import torch


class _FakeServerAdapter:
    def __init__(self, model_type="qwen3_5_moe"):
        self.model_config = SimpleNamespace(
            lora={"sync_mode": "fast", "merge": False},
            hf_config=SimpleNamespace(
                model_type=model_type, architectures=["Qwen3_5MoeForConditionalGeneration"]
            ),
        )
        self.device_mesh = {"infer_tp": SimpleNamespace(get_local_rank=lambda: 0)}
        self.slow_calls: list = []

    async def update_weights(self, weights, global_steps=None, **kwargs):  # verl stock (slow)
        self.slow_calls.append((global_steps, list(weights)))

    async def _init_server_adapter(self):
        return None

    def wrap_lora_params(self, peft_config, weights):
        list(weights)
        return {"peft_type": "LORA", "r": 32, "target_modules": "all"}, "payload"


@pytest.fixture
def fake_stack(monkeypatch):
    """Fake verl ServerAdapter + sglang weight-sync helpers; returns the adapter class."""
    cls = type("ServerAdapter", (_FakeServerAdapter,), {})
    mods = {
        "verl": types.ModuleType("verl"),
        "verl.workers": types.ModuleType("verl.workers"),
        "verl.workers.rollout": types.ModuleType("verl.workers.rollout"),
        "verl.workers.rollout.sglang_rollout": types.ModuleType(
            "verl.workers.rollout.sglang_rollout"
        ),
        "verl.workers.rollout.sglang_rollout.sglang_rollout": types.ModuleType("x"),
        "verl.workers.rollout.sglang_rollout.utils": types.ModuleType("y"),
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.weight_sync": types.ModuleType("sglang.srt.weight_sync"),
        "sglang.srt.weight_sync.utils": types.ModuleType("z"),
    }
    mods["verl.workers.rollout.sglang_rollout.sglang_rollout"].ServerAdapter = cls
    mods["verl.workers.rollout.sglang_rollout.utils"].SGLANG_LORA_NAME = "lora"
    mods["sglang.srt.weight_sync.utils"]._preprocess_tensor_for_update_weights = lambda t: t
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return cls


def _qwen_raw_tensors():
    r = 4
    names = {
        "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": (r, 16),
        "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight": (24, r),
        "base_model.model.model.layers.0.linear_attn.in_proj_z.lora_A.weight": (r, 16),
        "base_model.model.model.layers.0.linear_attn.in_proj_z.lora_B.weight": (8, r),
        "base_model.model.model.layers.0.linear_attn.in_proj_b.lora_A.weight": (r, 16),
        "base_model.model.model.layers.0.linear_attn.in_proj_b.lora_B.weight": (2, r),
        "base_model.model.model.layers.0.linear_attn.in_proj_a.lora_A.weight": (r, 16),
        "base_model.model.model.layers.0.linear_attn.in_proj_a.lora_B.weight": (2, r),
        "base_model.model.model.layers.0.mlp.experts.base_layer.lora_A.weight": (8 * 1, 16),
        "base_model.model.model.layers.0.mlp.experts.base_layer.lora_B.weight": (32, 8 * 1),
    }
    g = torch.Generator().manual_seed(0)
    return [(n, torch.randn(*s, generator=g).to(torch.bfloat16)) for n, s in names.items()]


def test_qwen_fast_payload_is_slow_payload(fake_stack):
    from grpo_library.patches.gemma4_fast_sync import _materialize_text_tensors

    raw = _qwen_raw_tensors()
    out = _materialize_text_tensors(iter(raw), model_type="qwen3_5_moe")
    assert [n for n, _ in out] == [n for n, _ in raw]
    assert all(torch.equal(a, b) for (_, a), (_, b) in zip(out, raw))
    assert not any("in_proj_qkvz" in n or "in_proj_ba" in n or "gate_up_proj" in n for n, _ in out)


def test_gemma_fast_payload_drops_only_vision(fake_stack, monkeypatch):
    lfs = types.ModuleType("lfs")

    def view(tensors):
        return [(n, t) for n, t in tensors if "vision_tower" not in n]

    lfs.gemma4_text_serving_adapter_view = view
    monkeypatch.setitem(sys.modules, "sglang.srt.weight_sync.lora_fast_sync", lfs)
    from grpo_library.patches.gemma4_fast_sync import _materialize_text_tensors

    t = torch.zeros(2, 2, dtype=torch.bfloat16)
    raw = [
        ("m.language_model.layers.0.q_proj.lora_A.weight", t),
        ("m.vision_tower.q_proj.lora_A.weight", t),
    ]
    out = _materialize_text_tensors(raw, model_type="gemma4")
    assert [n for n, _ in out] == ["m.language_model.layers.0.q_proj.lora_A.weight"]


def _install(fake_stack, monkeypatch, profile: bool):
    import grpo_library.patches.gemma4_fast_sync as gfs

    calls = []

    async def fake_fast_update(
        server_adapter, tensors, peft_config, global_steps, config_dict=None
    ):
        calls.append((global_steps, [n for n, _ in tensors], config_dict))
        gfs.LAST_FAST_SYNC_PROFILE.update(
            mode_inner="fast", pack=0.01, post=0.02, flush=0.0, bytes=10, tensors=len(tensors)
        )
        return {"success": True}

    monkeypatch.setattr(gfs, "_fast_update", fake_fast_update)
    gfs.install_verl_gemma4_fast_sync()
    if profile:
        monkeypatch.setenv("GRPO_PROFILE_UPDATE_WEIGHTS", "1")
        import grpo_library.patches.uw_profile as uwp

        monkeypatch.setattr(uwp, "_INSTALLED", False)
        monkeypatch.setattr(uwp, "_patch_rollout_mode", lambda: None)
        uwp.apply_update_weights_profiling()
    return calls


@pytest.mark.parametrize("profile", [False, True])
def test_registration_then_fast(fake_stack, monkeypatch, capsys, profile):
    calls = _install(fake_stack, monkeypatch, profile)
    adapter = fake_stack()
    raw = _qwen_raw_tensors()
    kw = dict(peft_config=object(), base_sync_done=True)

    asyncio.run(adapter.update_weights((x for x in raw), global_steps=1, **kw))
    # registration: slow path got every tensor (not the exhausted generator)
    assert len(adapter.slow_calls) == 1
    step, got = adapter.slow_calls[0]
    assert step == 1 and [n for n, _ in got] == [n for n, _ in raw]
    assert all(torch.equal(a, b) for (_, a), (_, b) in zip(got, raw))
    assert calls == []

    asyncio.run(adapter.update_weights((x for x in raw), global_steps=2, **kw))
    assert len(adapter.slow_calls) == 1, "fast update must not run the slow path"
    assert len(calls) == 1
    step, names, config_dict = calls[0]
    assert step == 2 and names == [n for n, _ in raw]
    assert config_dict == {
        "peft_type": "LORA",
        "r": 32,
        "target_modules": "all",
    }  # slow path's config
    out = capsys.readouterr().out
    if profile:
        assert "mode=register(slow)" in out and "mode=fast" in out
    else:
        assert "grpo-uw-profile" not in out


def test_parity_step_reloads_through_slow(fake_stack, monkeypatch):
    monkeypatch.setenv("GRPO_FAST_SYNC_PARITY_STEPS", "3")
    calls = _install(fake_stack, monkeypatch, profile=False)
    adapter = fake_stack()
    raw = _qwen_raw_tensors()
    kw = dict(peft_config=object(), base_sync_done=True)
    for _ in range(4):  # verl's rollout_mode passes no global_steps; parity counts sync calls
        asyncio.run(adapter.update_weights(iter(raw), **kw))
    assert len(calls) == 3
    assert len(adapter.slow_calls) == 2  # registration (call 1) + parity reload after fast call 3


def test_ipc_shareable_copies_cpu_passthrough():
    from grpo_library.patches.gemma4_fast_sync import _ipc_shareable_copies

    items = [("a", torch.ones(2)), ("b", torch.zeros(3))]
    assert _ipc_shareable_copies(items) == items


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_ipc_shareable_copies_are_non_expandable():
    from grpo_library.patches.gemma4_fast_sync import _ipc_shareable_copies

    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    src = [("a", torch.randn(1 << 20, device="cuda")), ("b", torch.randn(3, 5, device="cuda"))]
    out = _ipc_shareable_copies(src)
    assert all(torch.equal(x, y) for (_, x), (_, y) in zip(src, out))
    ptrs = {t.untyped_storage().data_ptr() for _, t in out}
    assert len(ptrs) == 1  # one flat buffer
    segs = torch.cuda.memory_snapshot()
    ptr = next(iter(ptrs))
    seg = next(s for s in segs if s["address"] <= ptr < s["address"] + s["total_size"])
    assert not seg["is_expandable"]
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")


def test_lora_serving_overrides(monkeypatch):
    from grpo_library.launcher import _lora_serving_overrides

    monkeypatch.delenv("GRPO_LORA_BACKEND", raising=False)
    monkeypatch.delenv("GRPO_MAX_LORAS_PER_BATCH", raising=False)
    assert _lora_serving_overrides(False) == _lora_serving_overrides(
        True
    )  # MoE default: triton / 2 for both
    fast = _lora_serving_overrides(True)
    assert "+actor_rollout_ref.rollout.engine_kwargs.sglang.lora_backend=triton" in fast
    assert "+actor_rollout_ref.rollout.engine_kwargs.sglang.max_loras_per_batch=2" in fast
    monkeypatch.setenv("GRPO_LORA_BACKEND", "triton")
    monkeypatch.setenv("GRPO_MAX_LORAS_PER_BATCH", "2")
    assert _lora_serving_overrides(False) == fast


def test_lora_serving_opt_out_and_dense_untouched(monkeypatch):
    from grpo_library.config import load_config
    from grpo_library.launcher import _lora_serving_overrides, build_verl_overrides

    monkeypatch.setenv("GRPO_LORA_BACKEND", "csgmv")
    monkeypatch.setenv("GRPO_MAX_LORAS_PER_BATCH", "8")
    assert _lora_serving_overrides(False) == [
        "+actor_rollout_ref.rollout.engine_kwargs.sglang.lora_backend=csgmv",
        "+actor_rollout_ref.rollout.engine_kwargs.sglang.max_loras_per_batch=8",
    ]
    monkeypatch.delenv("GRPO_LORA_BACKEND")
    monkeypatch.delenv("GRPO_MAX_LORAS_PER_BATCH")
    monkeypatch.delenv("GRPO_ENV", raising=False)
    dense = build_verl_overrides(load_config("configs/examples/qwen3-8b-grpo-smoke.yaml"))
    assert not [o for o in dense if "lora_backend" in o or "max_loras_per_batch" in o]
