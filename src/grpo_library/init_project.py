"""Scaffold per-project GRPO configs and directories."""

from __future__ import annotations

from pathlib import Path

import yaml

from grpo_library.registry import REGISTRY, resolve_model_path


def _default_reward_path() -> str:
    return str((Path(__file__).resolve().parent / "rewards" / "math.py").resolve())


def init_project(
    project_root: str,
    run_name: str,
    model: str,
    reward_path: str | None = None,
    reward_name: str = "compute_score",
    output_subdir: str = "grpo",
    system_prompt: str | None = None,
    system_prompt_file: str | None = None,
) -> Path:
    root = Path(project_root)
    spec = REGISTRY.get(model)
    if spec is None:
        raise KeyError(f"Unknown model: {model}. Known: {', '.join(REGISTRY)}")

    model_path = resolve_model_path(model)
    reward = reward_path or _default_reward_path()

    config = {
        "version": 1,
        "run_name": run_name,
        "model": {
            "name": model,
            "path": model_path,
            "cache_dir": str((root / ".cache/huggingface").resolve()),
        },
        "data": {
            "cache_dir": str((root / output_subdir / ".cache/prepared").resolve()),
            "max_prompt_length": 256,
            "max_response_length": 256,
            "train_batch_size": 8,
            "system_prompt": system_prompt,
            "system_prompt_file": system_prompt_file,
        },
        "lora": {
            "rank": 32,
            "alpha": 64,
            "target_modules": "all-linear-and-embedding",
            "modules_to_save": [],
            "merge": spec.lora_merge,
        },
        "rollout": {
            "engine": spec.rollout_engine,
            "tensor_parallel_size": spec.tensor_parallel_size,
            "gpu_memory_utilization": 0.45,
            "n": 2,
        },
        "algorithm": {
            "name": "grpo",
            "loss_agg_mode": "token-mean",
            "use_kl_loss": True,
            "kl_loss_coef": 0.001,
            "length_penalty": {
                "enabled": False,
                "mode": "dapo_soft",
                "coef": 1.0,
                "buffer_len": 512,
            },
            "filter_groups": {"enabled": False, "metric": "score", "max_num_gen_batches": 0},
        },
        "actor": {
            "learning_rate": 3e-5,
            "weight_decay": 0.01,
            "lr_scheduler_type": "constant",
            "warmup_steps": 0,
            "warmup_ratio": 0.0,
            "min_lr_ratio": 0.0,
            "betas": [0.9, 0.999],
            "ppo_mini_batch_size": 8,
            "ppo_micro_batch_size_per_gpu": 1,
            "grad_clip": 1.0,
            "param_offload": False,
            "optimizer_offload": False,
            "fsdp_strategy": "fsdp",
        },
        "reward": {
            "path": str(Path(reward).resolve()),
            "name": reward_name,
            "use_transcript": False,
        },
        "training": {
            "output_dir": str((root / output_subdir / "outputs" / run_name).resolve()),
            "total_epochs": 1,
            "save_freq": 50,
            "test_freq": -1,
            "val_before_train": False,
            "log_val_generations": 2,
            "max_steps": 2,
        },
        "distributed": {
            "nnodes": 1,
            "n_gpus_per_node": 8,
        },
        "logging": {
            "wandb_enabled": False,
            "wandb_project": "grpo-lib",
            "wandb_entity": None,
            "wandb_run_name": None,
            "wandb_tags": None,
            "wandb_mode": "online",
            "metrics_jsonl": True,
            "log_interval": 1,
        },
    }

    config_dir = root / output_subdir / "configs"
    output_dir = root / output_subdir / "outputs" / run_name
    cache_dir = root / ".cache/huggingface"
    for d in (config_dir, output_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    config_path = config_dir / f"{run_name}.yaml"
    config_path.write_text(yaml.dump(config, sort_keys=False, default_flow_style=False))
    return config_path
