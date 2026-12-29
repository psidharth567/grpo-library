"""Command line: the quickstart config, dry run, and readable errors (CPU only)."""

import os
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("pyarrow")

from grpo_library.cli import main

ROOT = Path(__file__).resolve().parents[1]
QUICKSTART = "examples/quickstart/config.yaml"


@pytest.fixture(autouse=True)
def _repo_root(monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("GRPO_DEBUG", raising=False)


def _quickstart(tmp_path, *replacements):
    text = (ROOT / QUICKSTART).read_text()
    text = text.replace("data:\n", f"data:\n  cache_dir: {tmp_path}/prepared\n")
    for old, new in replacements:
        assert old in text
        text = text.replace(old, new)
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return str(path)


def test_quickstart_dry_run(tmp_path, capsys):
    assert main(["train", "--config", _quickstart(tmp_path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "config OK: quickstart" in out
    assert "actor_rollout_ref.rollout.n=8" in out
    assert (tmp_path / "prepared/quickstart/train.parquet").is_file()


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("name: qwen3-8b", "nmae: qwen3-8b", "nmae"),
        ("quickstart/reward.py", "quickstart/typo.py", "reward.path does not exist"),
        ("quickstart/train.jsonl", "quickstart/typo.jsonl", "dataset not found"),
    ],
)
def test_mistakes_give_one_readable_error(tmp_path, capsys, old, new, message):
    assert main(["train", "--config", _quickstart(tmp_path, (old, new)), "--dry-run"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and message in err and "Traceback" not in err


def test_quickstart_reward():
    from grpo_library.rewards.transcript import load_reward_fn

    reward = load_reward_fn("examples/quickstart/reward.py")
    assert reward(r"so \boxed{1}, no: \boxed{42}", "42") == 1.0
    assert reward("42", "42") == 0.0


def _run_script(tmp_path, *args, **env):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "docker").write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    (fake / "docker").chmod(0o755)
    clean = {k: v for k, v in os.environ.items() if not k.startswith("GRPO_")}
    clean.update(PATH=f"{fake}:{os.environ['PATH']}", HF_HOME=str(tmp_path / "hf"), **env)
    return subprocess.run(["scripts/run.sh", *args], env=clean, capture_output=True, text=True)


def test_run_script_builds_the_docker_command(tmp_path):
    result = _run_script(tmp_path, QUICKSTART, "train", "--dry-run", GPUS="0,1", HF_TOKEN="s3cret")
    argv = result.stdout.splitlines()
    assert result.returncode == 0, result.stderr
    assert '"device=0,1"' in argv and f"{ROOT}:/workspace" in argv
    assert argv[-4:] == ["train", "--config", QUICKSTART, "--dry-run"]
    assert "HF_TOKEN" in argv and "s3cret" not in result.stdout
    assert "GRPO_ENV" in argv


def test_run_script_rejects_a_missing_config(tmp_path):
    result = _run_script(tmp_path, "nope.yaml")
    assert result.returncode == 2 and "config not found" in result.stderr


def test_readme_config_is_valid(tmp_path, monkeypatch):
    import re

    import yaml

    from grpo_library.config import ExperimentConfig

    (tmp_path / "rewards").mkdir()
    (tmp_path / "rewards/my_reward.py").write_text("")
    blocks = re.findall(r"```yaml\n(.*?)```", (ROOT / "README.md").read_text(), re.S)
    assert blocks
    monkeypatch.chdir(tmp_path)
    for block in blocks:
        ExperimentConfig.model_validate(yaml.safe_load(block))


@pytest.mark.parametrize("name", ["config-1gpu", "config-small"])
def test_single_gpu_config_uses_one_gpu_everywhere(capsys, name):
    assert main(["train", "--config", f"examples/quickstart/{name}.yaml", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "trainer.n_gpus_per_node=1\n" in out
    assert "rollout.tensor_model_parallel_size=1\n" in out
