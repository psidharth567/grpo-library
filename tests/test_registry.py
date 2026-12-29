"""Model path resolution (CPU only)."""

import pytest

from grpo_library.registry import REGISTRY, resolve_model_path


def _model_dir(path, weights=True):
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    if weights:
        (path / "model.safetensors").write_bytes(b"")
    return path


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("GRPO_WEIGHTS_DIR", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)


def test_falls_back_to_hub_id():
    assert resolve_model_path("qwen3-8b") == "Qwen/Qwen3-8B"


def test_weights_dir_wins_over_cache(tmp_path, monkeypatch):
    local = _model_dir(tmp_path / "weights" / "Qwen3-8B")
    snap = _model_dir(tmp_path / "hf" / "hub" / "models--Qwen--Qwen3-8B" / "snapshots" / "abc")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert resolve_model_path("qwen3-8b") == str(snap)
    monkeypatch.setenv("GRPO_WEIGHTS_DIR", str(tmp_path / "weights"))
    assert resolve_model_path("qwen3-8b") == str(local)


def test_incomplete_snapshot_is_skipped(tmp_path):
    _model_dir(tmp_path / "hub" / "models--Qwen--Qwen3-8B" / "snapshots" / "abc", weights=False)
    assert resolve_model_path("qwen3-8b", str(tmp_path)) == "Qwen/Qwen3-8B"


def test_unknown_key_lists_known_models():
    with pytest.raises(KeyError, match="qwen3-8b"):
        resolve_model_path("nope")
    assert all(key == spec.key for key, spec in REGISTRY.items())


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("qwen3-0.6b", "all-linear"),
        ("llama-3.2-1b-instruct", "all-linear"),
        ("llama-3.1-8b-instruct", "all-linear-and-embedding"),
        ("qwen3-8b", "all-linear-and-embedding"),
    ],
)
def test_tied_models_leave_the_shared_matrix_out_of_lora(model, expected):
    from types import SimpleNamespace

    from grpo_library.launcher import _lora_targets

    default = SimpleNamespace(target_modules="all-linear-and-embedding")
    assert (
        _lora_targets(SimpleNamespace(model=SimpleNamespace(name=model), lora=default)) == expected
    )
    explicit = SimpleNamespace(target_modules=["q_proj"])
    assert _lora_targets(SimpleNamespace(model=SimpleNamespace(name=model), lora=explicit)) == [
        "q_proj"
    ]
