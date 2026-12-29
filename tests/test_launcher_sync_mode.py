from types import SimpleNamespace

import pytest

from grpo_library.launcher import _resolve_gemma_sync_mode


def _gemma_config(sync_mode: str = "default", lora_fast_sync: bool = False):
    return SimpleNamespace(
        lora=SimpleNamespace(sync_mode=sync_mode),
        rollout=SimpleNamespace(lora_fast_sync=lora_fast_sync),
    )


def test_config_slow_beats_env_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMMA4_LORA_SYNC_MODE", "fast")
    assert _resolve_gemma_sync_mode(_gemma_config(sync_mode="default")) == "slow"
    assert _resolve_gemma_sync_mode(_gemma_config(sync_mode="slow")) == "slow"


def test_config_fast_beats_env_slow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMMA4_LORA_SYNC_MODE", "slow")
    assert _resolve_gemma_sync_mode(_gemma_config(sync_mode="fast")) == "fast"


def test_default_maps_to_slow_not_env_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMMA4_LORA_SYNC_MODE", "fast")
    assert _resolve_gemma_sync_mode(_gemma_config(sync_mode="default")) == "slow"


def _graph_config(cuda_graph_max_bs=1):
    from grpo_library.launcher import _rollout_graph_overrides

    cfg = SimpleNamespace(
        rollout=SimpleNamespace(cuda_graph_max_bs=cuda_graph_max_bs, n=2),
        data=SimpleNamespace(train_batch_size=8),
    )
    return _rollout_graph_overrides(cfg)


def test_graph_caps_single_bs_for_dense() -> None:
    ov = _graph_config(cuda_graph_max_bs=1)
    assert "+actor_rollout_ref.rollout.engine_kwargs.sglang.cuda_graph_bs=[1]" in ov
    assert "+actor_rollout_ref.rollout.engine_kwargs.sglang.cuda_graph_max_bs=1" in ov


def test_graph_caps_cover_batch_when_unset() -> None:
    ov = _graph_config(cuda_graph_max_bs=None)
    joined = " ".join(ov)
    assert "cuda_graph_bs=" in joined
    assert "16" in joined  # 8 batch * n2


def test_graph_caps_cover_smoke_batch() -> None:
    ov = _graph_config(cuda_graph_max_bs=16)
    joined = " ".join(ov)
    assert "16" in joined
    assert "cuda_graph_bs=" in joined


def test_cuda_graph_env_override_applies_on_frozen_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # RolloutConfig is frozen=True; the env knob must still take effect.
    from grpo_library.config import ExperimentConfig

    cfg = ExperimentConfig.model_validate(
        {
            "run_name": "t",
            "model": {"name": "qwen3-8b", "path": None},
            "rollout": {"cuda_graph_max_bs": 1, "n": 2},
            "data": {"train_batch_size": 8},
            "training": {"output_dir": "/tmp/t", "max_steps": 2},
            "reward": {"name": "compute_score", "path": "src/grpo_library/rewards/math.py"},
        }
    )
    from grpo_library.launcher import _rollout_graph_overrides

    monkeypatch.setenv("GRPO_CUDA_GRAPH_MAX_BS", "16")
    joined = " ".join(_rollout_graph_overrides(cfg))
    assert "16" in joined
    assert "cuda_graph_bs=" in joined


def test_fa3_rollout_opt_in_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from grpo_library.launcher import _resolve_rollout_backend

    cfg = SimpleNamespace(
        model=SimpleNamespace(name="gemma4-26b", path=""),
        rollout=SimpleNamespace(attention_backend="triton"),
    )
    monkeypatch.delenv("GRPO_FORCE_FA3_ROLLOUT", raising=False)
    monkeypatch.delenv("GRPO_FORCE_FLASHINFER_MOE", raising=False)
    assert _resolve_rollout_backend(cfg) == "triton"


def test_fa3_rollout_opt_in_requests_fa3(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import sys
    import types
    from types import SimpleNamespace

    from grpo_library.launcher import _resolve_rollout_backend

    cfg = SimpleNamespace(
        model=SimpleNamespace(name="gemma4-26b", path=""),
        rollout=SimpleNamespace(attention_backend="triton"),
    )
    # Fake flash_attn_3 presence so the opt-in path is exercised on hosts
    # without the GPU package (the real import happens inside the image).
    fake = types.ModuleType("flash_attn_3")
    monkeypatch.setitem(sys.modules, "flash_attn_3", fake)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setenv("GRPO_FORCE_FA3_ROLLOUT", "1")
    assert _resolve_rollout_backend(cfg) == "fa3"


def _rollout(ep_on=False, ep_size=1):
    from types import SimpleNamespace

    return SimpleNamespace(enable_expert_parallel=ep_on, expert_parallel_size=ep_size)


def test_ep_size_alone_does_not_enable_ep(monkeypatch: pytest.MonkeyPatch) -> None:
    from grpo_library.launcher import _is_ep_requested

    monkeypatch.setenv("GRPO_ENABLE_EP", "0")
    monkeypatch.setenv("GRPO_EP_SIZE", "8")
    assert _is_ep_requested(_rollout(ep_on=False, ep_size=1)) is False


def test_ep_enable_env_or_config_enables_ep(monkeypatch: pytest.MonkeyPatch) -> None:
    from grpo_library.launcher import _is_ep_requested

    monkeypatch.setenv("GRPO_ENABLE_EP", "1")
    monkeypatch.setenv("GRPO_EP_SIZE", "8")
    assert _is_ep_requested(_rollout(ep_on=False, ep_size=1)) is True
    monkeypatch.setenv("GRPO_ENABLE_EP", "0")
    monkeypatch.delenv("GRPO_EP_SIZE", raising=False)
    assert _is_ep_requested(_rollout(ep_on=True, ep_size=8)) is True
    assert _is_ep_requested(_rollout(ep_on=False, ep_size=8)) is True


def _moe_config(sync_mode="default", merge=False, tp=8, n_gpus=8, nnodes=1, engine="sglang"):
    return SimpleNamespace(
        lora=SimpleNamespace(sync_mode=sync_mode, merge=merge),
        rollout=SimpleNamespace(lora_fast_sync=False, engine=engine, tensor_parallel_size=tp),
        distributed=SimpleNamespace(n_gpus_per_node=n_gpus, nnodes=nnodes),
    )


def test_default_is_fast_for_validated_moe_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GRPO_MOE_FAST_SYNC", raising=False)
    monkeypatch.setenv("GEMMA4_LORA_SYNC_MODE", "slow")  # the image entrypoint always exports this
    assert _resolve_gemma_sync_mode(_moe_config()) == "fast"
    assert _resolve_gemma_sync_mode(_moe_config(sync_mode="slow")) == "slow"


def test_default_stays_slow_outside_validated_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GRPO_MOE_FAST_SYNC", raising=False)
    assert _resolve_gemma_sync_mode(_moe_config(merge=True)) == "slow"
    assert _resolve_gemma_sync_mode(_moe_config(tp=4)) == "slow"
    assert _resolve_gemma_sync_mode(_moe_config(nnodes=2)) == "slow"
    assert _resolve_gemma_sync_mode(_moe_config(engine="vllm")) == "slow"
    monkeypatch.setenv("GRPO_MOE_FAST_SYNC", "0")
    assert _resolve_gemma_sync_mode(_moe_config()) == "slow"


def test_multinode_fast_sync_refused_only_for_cross_node_engines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from grpo_library.launcher import _check_multinode_fast_sync

    monkeypatch.delenv("GRPO_GEMMA_FAST_FALLBACK", raising=False)
    _check_multinode_fast_sync(_moe_config(sync_mode="fast"))  # single node
    _check_multinode_fast_sync(_moe_config(sync_mode="fast", nnodes=2))  # one TP8 engine per node
    _check_multinode_fast_sync(_moe_config(sync_mode="fast", nnodes=2, tp=4))
    with pytest.raises(ValueError, match="sync_mode: slow"):
        _check_multinode_fast_sync(_moe_config(sync_mode="fast", nnodes=2, tp=16))
    monkeypatch.setenv("GRPO_GEMMA_FAST_FALLBACK", "1")  # explicit downgrade-to-slow path
    _check_multinode_fast_sync(_moe_config(sync_mode="fast", nnodes=2, tp=16))
