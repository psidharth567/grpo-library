"""Python API: reward serialization, override validation (CPU only)."""

import importlib.util

import pytest

pytest.importorskip("dill")

from grpo_library.api import build_config, write_reward_module


def _load(path):
    spec = importlib.util.spec_from_file_location("reward_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def transcript_reward(transcript, ground_truth, extra_info=None):
    question, answer = transcript[-2]["content"], transcript[-1]["content"]
    return float(question == "2+2?" and ground_truth in answer)


def test_generated_reward_module_is_importable_and_sees_the_prompt(tmp_path):
    module = _load(write_reward_module(transcript_reward, tmp_path))
    info = {"prompt": [{"role": "user", "content": "2+2?"}]}
    assert module.compute_score("math", "it is 4", "4", info) == 1.0
    assert module.compute_score("math", "it is 5", "4", info) == 0.0
    assert module.compute_score("math", "it is 4", "4", {}) == 0.0  # no prompt available


def test_overrides_reach_the_config(tmp_path):
    cfg = build_config(
        transcript_reward,
        model="qwen3-8b",
        project_root=tmp_path,
        n_rollouts=8,
        max_steps=5,
        system_prompt="Be brief.",
        extra_config={"lora": {"rank": 16}},
    )
    assert (cfg.rollout.n, cfg.training.max_steps, cfg.lora.rank) == (8, 5, 16)
    assert cfg.lora.alpha == 64  # siblings of an overridden field survive
    assert cfg.data.system_prompt == "Be brief."


def test_unknown_override_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="rnak"):
        build_config(
            transcript_reward,
            model="qwen3-8b",
            project_root=tmp_path,
            extra_config={"lora": {"rnak": 16}},
        )
