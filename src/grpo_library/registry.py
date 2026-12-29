"""Model registry with rollout engine and LoRA defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

RolloutEngine = Literal["sglang"]


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_repo: str
    rollout_engine: RolloutEngine
    lora_merge: bool
    tensor_parallel_size: int
    is_moe: bool
    # The embedding and LM head share one matrix (small Llama and Qwen3 models).
    tied_embeddings: bool = False


REGISTRY: dict[str, ModelSpec] = {
    "qwen3-0.6b": ModelSpec(
        key="qwen3-0.6b",
        hf_repo="Qwen/Qwen3-0.6B",
        rollout_engine="sglang",
        lora_merge=False,
        tensor_parallel_size=1,
        is_moe=False,
        tied_embeddings=True,
    ),
    "qwen3-1.7b": ModelSpec(
        key="qwen3-1.7b",
        hf_repo="Qwen/Qwen3-1.7B",
        rollout_engine="sglang",
        lora_merge=False,
        tensor_parallel_size=1,
        is_moe=False,
        tied_embeddings=True,
    ),
    "qwen3-4b": ModelSpec(
        key="qwen3-4b",
        hf_repo="Qwen/Qwen3-4B",
        rollout_engine="sglang",
        lora_merge=False,
        tensor_parallel_size=1,
        is_moe=False,
        tied_embeddings=True,
    ),
    "llama-3.2-1b-instruct": ModelSpec(
        key="llama-3.2-1b-instruct",
        hf_repo="meta-llama/Llama-3.2-1B-Instruct",
        rollout_engine="sglang",
        lora_merge=False,
        tensor_parallel_size=1,
        is_moe=False,
        tied_embeddings=True,
    ),
    "llama-3.2-3b-instruct": ModelSpec(
        key="llama-3.2-3b-instruct",
        hf_repo="meta-llama/Llama-3.2-3B-Instruct",
        rollout_engine="sglang",
        lora_merge=False,
        tensor_parallel_size=1,
        is_moe=False,
        tied_embeddings=True,
    ),
    "llama-3.1-8b-instruct": ModelSpec(
        key="llama-3.1-8b-instruct",
        hf_repo="meta-llama/Llama-3.1-8B-Instruct",
        rollout_engine="sglang",
        lora_merge=False,
        tensor_parallel_size=1,
        is_moe=False,
    ),
    "qwen3.5-9b": ModelSpec(
        key="qwen3.5-9b",
        hf_repo="Qwen/Qwen3.5-9B",
        rollout_engine="sglang",
        lora_merge=False,
        tensor_parallel_size=2,
        is_moe=False,
    ),
    "qwen3.5-35b-a3b": ModelSpec(
        key="qwen3.5-35b-a3b",
        hf_repo="Qwen/Qwen3.5-35B-A3B",
        rollout_engine="sglang",
        lora_merge=False,
        tensor_parallel_size=4,
        is_moe=True,
    ),
    "gemma4-26b-a4b-it": ModelSpec(
        key="gemma4-26b-a4b-it",
        hf_repo="google/gemma-4-26B-A4B-it",
        rollout_engine="sglang",
        lora_merge=False,
        tensor_parallel_size=8,
        is_moe=True,
    ),
    "olmo3-32b-think-dpo": ModelSpec(
        key="olmo3-32b-think-dpo",
        hf_repo="allenai/Olmo-3-32B-Think-DPO",
        rollout_engine="sglang",
        lora_merge=False,
        tensor_parallel_size=4,
        is_moe=False,
    ),
    "qwen3-8b": ModelSpec(
        key="qwen3-8b",
        hf_repo="Qwen/Qwen3-8B",
        rollout_engine="sglang",
        lora_merge=False,
        tensor_parallel_size=2,
        is_moe=False,
    ),
    "qwen3-14b": ModelSpec(
        key="qwen3-14b",
        hf_repo="Qwen/Qwen3-14B",
        rollout_engine="sglang",
        lora_merge=False,
        tensor_parallel_size=2,
        is_moe=False,
    ),
    "qwen3-32b": ModelSpec(
        key="qwen3-32b",
        hf_repo="Qwen/Qwen3-32B",
        rollout_engine="sglang",
        lora_merge=False,
        tensor_parallel_size=4,
        is_moe=False,
    ),
    "qwen3.8-27b": ModelSpec(
        key="qwen3.8-27b",
        hf_repo="Qwen/Qwen3.8-27B",
        rollout_engine="sglang",
        lora_merge=False,
        tensor_parallel_size=8,
        is_moe=False,
    ),
    "deepseek-r1-distill-llama-8b": ModelSpec(
        key="deepseek-r1-distill-llama-8b",
        hf_repo="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        rollout_engine="sglang",
        lora_merge=False,
        tensor_parallel_size=2,
        is_moe=False,
    ),
    "gemma4-31b-it": ModelSpec(
        key="gemma4-31b-it",
        hf_repo="google/gemma-4-31B-it",
        rollout_engine="sglang",
        lora_merge=False,
        tensor_parallel_size=8,
        is_moe=False,
    ),
}


_WEIGHT_FILES = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
)


def _has_weights(model_dir: Path) -> bool:
    return (model_dir / "config.json").is_file() and any(
        (model_dir / name).is_file() for name in _WEIGHT_FILES
    )


def _hub_cache_dirs(cache_dir: str | None) -> list[Path]:
    """Hub caches to search, in order: explicit ``cache_dir``, then ``$HF_HOME``."""
    roots = [cache_dir, os.environ.get("HF_HOME")]
    return [Path(root) / "hub" for root in roots if root]


def resolve_model_path(name_or_path: str, cache_dir: str | None = None) -> str:
    """Resolve a registry key or a local directory to something ``from_pretrained`` accepts.

    Order: local directory > ``$GRPO_WEIGHTS_DIR/<repo name or key>`` > newest complete
    snapshot in a Hugging Face cache > the Hub repo id (downloaded on first use).
    """
    path = Path(name_or_path)
    if (path / "config.json").is_file():
        return str(path.resolve())

    spec = REGISTRY.get(name_or_path)
    if spec is None:
        raise KeyError(f"Unknown model key: {name_or_path}. Known: {', '.join(REGISTRY)}")

    weights_dir = os.environ.get("GRPO_WEIGHTS_DIR")
    if weights_dir:
        for name in (spec.hf_repo.split("/")[-1], spec.key):
            candidate = Path(weights_dir) / name
            if _has_weights(candidate):
                return str(candidate.resolve())

    for hub in _hub_cache_dirs(cache_dir):
        snapshots = hub / f"models--{spec.hf_repo.replace('/', '--')}" / "snapshots"
        if not snapshots.is_dir():
            continue
        for snap in sorted(snapshots.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if _has_weights(snap):
                return str(snap.resolve())

    return spec.hf_repo


def resolve_model(name_or_path: str) -> ModelSpec | None:
    return REGISTRY.get(name_or_path)
