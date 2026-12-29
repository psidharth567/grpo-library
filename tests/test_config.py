import json
import pathlib

import pytest
import yaml

from grpo_library.config import load_config

REWARD = str(pathlib.Path(__file__).resolve().parents[1] / "src/grpo_library/rewards/math.py")


def _minimal_config(tmp_path: pathlib.Path, extra: dict | None = None):
    cfg = {
        "version": 1,
        "run_name": "test-run",
        "model": {"name": "qwen3.5-9b", "path": "/tmp", "cache_dir": ".cache/huggingface"},
        "data": {
            "cache_dir": ".cache/prepared",
            "max_prompt_length": 256,
            "max_response_length": 256,
            "train_batch_size": 8,
        },
        "reward": {"path": REWARD, "name": "compute_score"},
        "training": {"output_dir": str(tmp_path / "out"), "total_epochs": 1},
    }
    if extra:
        # deep merge for nested dicts
        for k, v in extra.items():
            if isinstance(v, dict) and k in cfg and isinstance(cfg[k], dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
        # ensure reward path remains valid if not overridden
        if "reward" in extra and "path" not in extra["reward"]:
            cfg["reward"]["path"] = REWARD
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.dump(cfg))
    return p


def test_load_minimal(tmp_path):
    p = _minimal_config(pathlib.Path(tmp_path))
    cfg = load_config(p)
    assert cfg.run_name == "test-run"
    assert cfg.model.name == "qwen3.5-9b"


def test_gemma_validation(tmp_path):
    p = _minimal_config(
        pathlib.Path(tmp_path),
        extra={
            "model": {
                "name": "gemma4-26b-a4b-it",
                "path": "gemma-4",
                "cache_dir": ".cache/huggingface",
            },
            "rollout": {"engine": "vllm", "tensor_parallel_size": 8},
        },
    )
    with pytest.raises(ValueError, match="sglang"):
        load_config(p)


def test_reward_path_must_exist(tmp_path):
    p = _minimal_config(
        pathlib.Path(tmp_path),
        extra={
            "reward": {"path": "/nonexistent/reward.py"},
        },
    )
    with pytest.raises(ValueError, match="reward.path"):
        load_config(p)


def test_gemma_fast_merge_validation(tmp_path):
    p = _minimal_config(
        pathlib.Path(tmp_path),
        extra={
            "model": {
                "name": "gemma4-26b-a4b-it",
                "path": "gemma-4",
                "cache_dir": ".cache/huggingface",
            },
            "rollout": {"engine": "sglang", "tensor_parallel_size": 8},
            "lora": {"sync_mode": "fast", "merge": True},
        },
    )
    with pytest.raises(ValueError, match="merge"):
        load_config(p)


def test_reshard_after_forward_default_and_override(tmp_path: pathlib.Path):
    from grpo_library.launcher import build_verl_overrides

    key = "actor_rollout_ref.actor.fsdp_config.reshard_after_forward="
    cfg = load_config(_minimal_config(tmp_path))
    assert cfg.actor.reshard_after_forward is True
    # Default must reproduce the previously hard-coded override.
    assert f"{key}true" in build_verl_overrides(cfg)

    cfg = load_config(_minimal_config(tmp_path, extra={"actor": {"reshard_after_forward": False}}))
    assert cfg.actor.reshard_after_forward is False
    ov = build_verl_overrides(cfg)
    assert f"{key}false" in ov
    assert f"{key}true" not in ov


def test_save_and_test_freq_defaults(tmp_path: pathlib.Path):
    from grpo_library.launcher import build_verl_overrides

    cfg = load_config(_minimal_config(tmp_path))
    assert cfg.training.save_freq == 50
    assert cfg.training.test_freq == -1
    ov = build_verl_overrides(cfg)
    assert "trainer.save_freq=50" in ov
    assert "trainer.test_freq=-1" in ov

    cfg = load_config(
        _minimal_config(tmp_path, extra={"training": {"save_freq": 1, "test_freq": 1}})
    )
    assert (cfg.training.save_freq, cfg.training.test_freq) == (1, 1)


def test_manual_expert_rank_warns_instead_of_crashing(tmp_path: pathlib.Path):
    """A function-local ``import warnings`` used to make this path raise UnboundLocalError."""
    from grpo_library.launcher import build_verl_overrides

    model = tmp_path / "gemma-4-moe"
    model.mkdir()
    text = {"num_experts": 128, "num_experts_per_tok": 8, "top_k_experts": 8}
    (model / "config.json").write_text(json.dumps({"model_type": "gemma4", "text_config": text}))
    cfg = load_config(
        _minimal_config(
            tmp_path,
            extra={
                "model": {"name": "gemma4-26b-a4b-it", "path": str(model)},
                "rollout": {"engine": "sglang", "tensor_parallel_size": 8},
                "lora": {"rank": 32, "expert_rank": 2},
            },
        )
    )
    with pytest.warns(UserWarning, match="expert_rank 2 != computed per-expert 4"):
        build_verl_overrides(cfg)


def test_example_configs_load_and_name_no_absolute_paths(monkeypatch):
    root = pathlib.Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)  # example paths are relative to the repo root
    paths = sorted((root / "configs/examples").glob("*.yaml"))
    assert paths
    for path in paths:
        load_config(path)
        assert ": /" not in path.read_text(), path.name
