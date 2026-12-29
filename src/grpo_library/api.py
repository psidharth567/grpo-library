"""Python API: train from a reward function instead of a YAML file."""

from __future__ import annotations

import inspect
import tempfile
from collections.abc import Callable
from pathlib import Path

from grpo_library.config import ExperimentConfig, load_config
from grpo_library.init_project import init_project
from grpo_library.launcher import run_training

RewardFn = Callable[..., float]

_TRANSCRIPT_PARAMS = ("transcript", "conversation", "messages")

# Imported by the verl reward workers, which only accept a file path.
_REWARD_MODULE = """\
import pathlib

import dill

from grpo_library.rewards.transcript import adapt_reward_fn

with open(pathlib.Path(__file__).with_name("reward_fn.pkl"), "rb") as f:
    compute_score = adapt_reward_fn(dill.load(f))
"""


def write_reward_module(reward_fn: RewardFn, directory: str | Path) -> Path:
    """Serialize a callable reward into an importable ``compute_score`` module."""
    import dill

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "reward_fn.pkl", "wb") as f:
        dill.dump(reward_fn, f, recurse=True)
    module = directory / "reward_module.py"
    module.write_text(_REWARD_MODULE)
    return module


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def build_config(
    reward_fn: RewardFn | str | Path,
    model: str = "qwen3.5-9b",
    run_name: str = "grpo-run",
    system_prompt: str | None = None,
    system_prompt_file: str | Path | None = None,
    project_root: str | Path = ".",
    train_batch_size: int = 8,
    n_rollouts: int = 2,
    max_steps: int = 2,
    use_transcript: bool | None = None,
    reward_name: str = "compute_score",
    extra_config: dict | None = None,
) -> ExperimentConfig:
    """Build the validated config that :func:`train` launches (no GPU needed)."""
    if callable(reward_fn):
        if use_transcript is None:
            params = inspect.signature(reward_fn).parameters
            use_transcript = any(name in params for name in _TRANSCRIPT_PARAMS)
        reward_path = write_reward_module(reward_fn, tempfile.mkdtemp(prefix="grpo_reward_"))
        # The generated module already adapts transcript rewards to verl's signature.
        reward_name, use_transcript = "compute_score", False
    else:
        reward_path = Path(reward_fn).resolve()

    config_path = init_project(
        project_root=str(Path(project_root).resolve()),
        run_name=run_name,
        model=model,
        reward_path=str(reward_path),
        reward_name=reward_name,
        system_prompt=system_prompt,
        system_prompt_file=str(Path(system_prompt_file).resolve()) if system_prompt_file else None,
    )
    overrides = {
        "data": {"train_batch_size": train_batch_size},
        "rollout": {"n": n_rollouts},
        "training": {"max_steps": max_steps},
        "reward": {"use_transcript": bool(use_transcript)},
    }
    raw = _merge(load_config(config_path).model_dump(), overrides)
    # Re-validate, so a typo in extra_config fails here and not on the cluster.
    return ExperimentConfig.model_validate(_merge(raw, extra_config or {}))


def train(reward_fn: RewardFn | str | Path, **kwargs) -> int:
    """Run GRPO training and return the exit code.

    ``reward_fn`` is a callable or a path to a ``.py`` file exporting ``compute_score``.
    A callable with a ``transcript`` parameter receives the whole conversation as a list of
    ``{"role", "content"}`` messages; one with ``solution_str`` receives the response text.
    The remaining keyword arguments are those of :func:`build_config`; ``extra_config``
    overrides any config field, e.g. ``{"lora": {"rank": 16}}``.
    """
    return run_training(build_config(reward_fn, **kwargs))
