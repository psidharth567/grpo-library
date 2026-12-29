"""Pydantic configuration schema for GRPO experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelConfig(StrictModel):
    name: str
    path: str | None = None
    revision: str | None = None
    cache_dir: str = ".cache/huggingface"
    trust_remote_code: bool = False
    language_model_only: bool = False


class DataConfig(StrictModel):
    path: str | None = None
    val_path: str | None = None
    prepared_dir: str | None = None
    cache_dir: str = ".cache/prepared"
    max_prompt_length: int = 512
    max_response_length: int = 512
    train_batch_size: int = 8
    filter_overlong_prompts: bool = True
    truncation: Literal["left", "right", "error"] = "left"
    system_prompt: str | None = None
    system_prompt_file: str | None = None


class LoraConfig(StrictModel):
    rank: int = 32
    alpha: int = 64
    target_modules: str | list[str] = "all-linear-and-embedding"
    modules_to_save: list[str] = Field(default_factory=list)
    merge: bool = False
    sync_mode: Literal["default", "fast", "slow"] = "default"
    expert_rank: int | None = None
    shared_expert_rank: int | None = None
    exclude_modules: str | None = None
    ensure_weight_tying: bool | None = None


class RolloutConfig(StrictModel):
    engine: Literal["sglang", "hf"] = "sglang"
    mode: Literal["sync", "async"] = "async"
    tensor_parallel_size: int = 2
    expert_parallel_size: int = 1
    enable_expert_parallel: bool = False
    gpu_memory_utilization: float = 0.70
    n: int = 4
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    enforce_eager: bool = False
    layered_summon: bool = False
    load_format: str = "safetensors"
    attention_backend: Literal["triton", "flashinfer", "fa3"] = "triton"
    cuda_graph_max_bs: int | None = None
    lora_fast_sync: bool = False
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 1024
    enable_chunked_prefill: bool = True
    enable_prefix_caching: bool = True
    multi_stage_wake_up: bool = False


class LengthPenaltyConfig(StrictModel):
    enabled: bool = False
    mode: Literal["dapo_soft", "linear", "cosine"] = "dapo_soft"
    coef: float = 1.0
    buffer_len: int = 512


class FilterGroupsConfig(StrictModel):
    enabled: bool = False
    metric: str | None = None
    max_num_gen_batches: int = 0


class AlgorithmConfig(StrictModel):
    name: Literal["grpo", "dr_grpo", "dapo"] = "grpo"
    adv_estimator: Literal["grpo", "dr_grpo", "dapo"] | None = None
    norm_adv_by_std_in_grpo: bool | None = None
    use_kl_in_reward: bool = False
    use_kl_loss: bool = True
    kl_loss_coef: float = 0.001
    kl_loss_type: str = "low_var_kl"
    entropy_coeff: float = 0.0
    loss_agg_mode: Literal["token-mean", "seq-mean-token-mean", "token-sum"] = "token-mean"
    loss_scale_factor: int | None = None
    clip_ratio: float = 0.2
    clip_ratio_low: float | None = None
    clip_ratio_high: float | None = None
    overlong_buffer_len: int | None = None
    overlong_buffer_enable: bool | None = None
    overlong_penalty_factor: float = 1.0
    length_penalty: LengthPenaltyConfig = Field(default_factory=LengthPenaltyConfig)
    filter_groups: FilterGroupsConfig = Field(default_factory=FilterGroupsConfig)

    @model_validator(mode="after")
    def _migrate_and_validate(self) -> AlgorithmConfig:
        if self.adv_estimator is not None and self.name == "grpo":
            alias = self.adv_estimator
            if alias in ("dr_grpo", "dapo"):
                object.__setattr__(self, "name", alias)
        if self.name == "dr_grpo":
            if self.norm_adv_by_std_in_grpo is None:
                object.__setattr__(self, "norm_adv_by_std_in_grpo", False)
            if self.loss_agg_mode == "token-mean":
                object.__setattr__(self, "loss_agg_mode", "token-mean")
            if self.loss_scale_factor is None:
                object.__setattr__(self, "loss_scale_factor", None)
        if self.name == "dapo":
            if self.norm_adv_by_std_in_grpo is None:
                object.__setattr__(self, "norm_adv_by_std_in_grpo", False)
            if self.clip_ratio_low is None:
                object.__setattr__(self, "clip_ratio_low", self.clip_ratio)
            if self.clip_ratio_high is None:
                object.__setattr__(self, "clip_ratio_high", 0.28)
            if self.overlong_buffer_len is None:
                object.__setattr__(self, "overlong_buffer_len", 512)
            if self.overlong_buffer_enable is None:
                object.__setattr__(self, "overlong_buffer_enable", True)
        if self.norm_adv_by_std_in_grpo is None:
            object.__setattr__(self, "norm_adv_by_std_in_grpo", True)
        if self.overlong_buffer_enable is None:
            object.__setattr__(
                self,
                "overlong_buffer_enable",
                self.length_penalty.enabled and self.length_penalty.mode == "dapo_soft",
            )
        if self.overlong_buffer_len is None and self.overlong_buffer_enable:
            object.__setattr__(self, "overlong_buffer_len", self.length_penalty.buffer_len)
        return self


class ActorConfig(StrictModel):
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    lr_scheduler_type: Literal["constant", "cosine"] = "constant"
    warmup_steps: int = 0
    warmup_ratio: float = 0.0
    min_lr_ratio: float = 0.0
    min_lr: float | None = None
    betas: list[float] = Field(default_factory=lambda: [0.9, 0.999])
    total_training_steps: int | None = None
    ppo_mini_batch_size: int = 16
    ppo_micro_batch_size_per_gpu: int = 4
    grad_clip: float = 1.0
    param_offload: bool = False
    optimizer_offload: bool = False
    fsdp_strategy: Literal["fsdp", "fsdp2"] = "fsdp"
    freeze_vision_tower: bool = False
    use_dynamic_bsz: bool = True
    use_torch_compile: bool = True
    ulysses_sequence_parallel_size: int = 1
    ppo_max_token_len_per_gpu: int = 16384
    entropy_from_logits_with_chunking: bool = False
    enable_gradient_checkpointing: bool = False
    use_liger: bool = False
    reshard_after_forward: bool = True

    @field_validator("warmup_steps")
    @classmethod
    def check_warmup_steps(cls, v: int) -> int:
        if v < 0:
            raise ValueError("warmup_steps must be >= 0")
        return v

    @field_validator("warmup_ratio")
    @classmethod
    def check_warmup_ratio(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("warmup_ratio must be in [0,1]")
        return v

    @field_validator("min_lr_ratio")
    @classmethod
    def check_min_lr_ratio(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("min_lr_ratio must be in [0,1]")
        return v

    @field_validator("betas")
    @classmethod
    def check_betas(cls, v: list[float]) -> list[float]:
        if len(v) != 2:
            raise ValueError("betas must have 2 values")
        if not all(0 < b < 1 for b in v):
            raise ValueError("betas must be in (0,1)")
        return v

    @model_validator(mode="after")
    def compute_min_lr_ratio(self) -> ActorConfig:
        if self.min_lr is not None:
            if self.learning_rate == 0:
                raise ValueError("learning_rate must be non-zero when min_lr is set")
            ratio = self.min_lr / self.learning_rate
            if not 0.0 <= ratio <= 1.0:
                raise ValueError(
                    f"min_lr {self.min_lr} must be in [0, learning_rate {self.learning_rate}]"
                )
            object.__setattr__(self, "min_lr_ratio", ratio)
        return self


class RewardConfig(StrictModel):
    path: str
    name: str = "compute_score"
    use_transcript: bool = False


class TrainingConfig(StrictModel):
    output_dir: str
    total_epochs: int = 1
    # Every-step save/validate was the old default; with the full-FSDP state
    # dict that meant ~50 GB of I/O and a sampled validation per step.
    save_freq: int = 50
    test_freq: int = -1
    val_before_train: bool = False
    log_val_generations: int = 2
    max_steps: int | None = None


class DistributedConfig(StrictModel):
    nnodes: int = 1
    n_gpus_per_node: int = 8
    nccl_timeout: int = 3600


class LoggingConfig(StrictModel):
    level: str = "INFO"
    wandb_enabled: bool = False
    wandb_project: str = "grpo-lib"
    wandb_entity: str | None = None
    wandb_run_name: str | None = None
    wandb_tags: list[str] | None = None
    wandb_mode: Literal["online", "offline", "disabled"] = "online"
    wandb_api_key: str | None = None
    metrics_jsonl: bool = True
    log_interval: int = 1


class ExperimentConfig(StrictModel):
    version: Literal[1] = 1
    run_name: str
    model: ModelConfig
    data: DataConfig
    lora: LoraConfig = Field(default_factory=LoraConfig)
    rollout: RolloutConfig = Field(default_factory=RolloutConfig)
    algorithm: AlgorithmConfig = Field(default_factory=AlgorithmConfig)
    actor: ActorConfig = Field(default_factory=ActorConfig)
    reward: RewardConfig | None = None
    training: TrainingConfig
    distributed: DistributedConfig = Field(default_factory=DistributedConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @field_validator("reward")
    @classmethod
    def reward_path_must_exist(cls, value: RewardConfig | None) -> RewardConfig | None:
        if value is None:
            return value
        if not Path(value.path).is_file():
            raise ValueError(f"reward.path does not exist: {value.path}")
        return value

    @model_validator(mode="after")
    def validate_reward_for_rl(self) -> ExperimentConfig:
        if self.reward is None:
            raise ValueError("reward is required for grpo/dr_grpo/dapo")
        return self

    @model_validator(mode="after")
    def validate_data_source(self) -> ExperimentConfig:
        if not self.data.path and not self.data.prepared_dir and not self.data.cache_dir:
            raise ValueError("data.path, data.prepared_dir, or data.cache_dir is required")
        return self

    @model_validator(mode="after")
    def validate_gemma_constraints(self) -> ExperimentConfig:
        is_moe = (
            "gemma" in self.model.name.lower()
            or "gemma-4" in (self.model.path or "").lower()
            or "gemma4" in self.model.name.lower()
            or "moe" in self.model.name.lower()
            or "a3b" in self.model.name.lower()
            or "a4b" in self.model.name.lower()
        )
        if is_moe:
            if self.rollout.engine != "sglang":
                raise ValueError(f"MoE requires rollout.engine=sglang, got {self.rollout.engine}")
            if (
                not self.rollout.enable_expert_parallel
                and self.rollout.expert_parallel_size == 1
                and self.rollout.tensor_parallel_size not in (2, 4, 8)
            ):
                raise ValueError(f"MoE TP must be 2/4/8, got {self.rollout.tensor_parallel_size}")
            if self.lora.sync_mode == "fast" and self.lora.merge:
                raise ValueError("Gemma fast sync requires lora.merge=false")
            if self.actor.fsdp_strategy == "fsdp2":
                object.__setattr__(self.actor, "fsdp_strategy", "fsdp")
        else:
            if self.rollout.tensor_parallel_size > self.distributed.n_gpus_per_node:
                raise ValueError(
                    f"TP {self.rollout.tensor_parallel_size} > n_gpus_per_node {self.distributed.n_gpus_per_node}"
                )
        return self


def load_config(path: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text())
    return ExperimentConfig.model_validate(raw)


def dump_resolved_config(config: ExperimentConfig, output_dir: str | Path) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "resolved_config.json"
    target.write_text(json.dumps(config.model_dump(), indent=2))
    return target
