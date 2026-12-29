import pytest

from grpo_library.gemma_env import build_pythonpath, gemma_ray_env_vars
from grpo_library.patches.apply import apply_all_patches


def test_patches_idempotent(tmp_path=None):
    pytest.importorskip("verl")
    apply_all_patches(["embed_tokens", "lm_head"])
    apply_all_patches(["embed_tokens", "lm_head"])  # second call should not crash


def test_pythonpath_includes_src():
    pp = build_pythonpath()
    assert "src" in pp


def test_ray_env_has_pythonpath():
    env = gemma_ray_env_vars()
    assert "PYTHONPATH" in env
    assert "GEMMA4_LORA_SYNC_MODE" in env
