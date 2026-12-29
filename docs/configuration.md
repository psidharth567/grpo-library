# Configuration

A run is one YAML file, validated by Pydantic before Ray starts. Unknown keys are errors. The
defaults live in [`config.py`](../src/grpo_library/config.py), and the resolved config is saved to
`<output_dir>/resolved_config.json`.

## Fields

Top-level keys (all validated by Pydantic, `extra="forbid"`):

| Section | Field | Default | Notes |
|---|---|---|---|
| `model` | `name` | — | registry key or HF id |
| | `path` | `null` (resolve) | local dir with `config.json` |
| | `cache_dir` | `.cache/huggingface` | |
| | `trust_remote_code` | `false` | set `true` for Gemma |
| `data` | `path` | `null` | `.jsonl` file, or a directory with `train.parquet` and `val*.parquet` |
| | `val_path` | `null` | `.jsonl` validation set; by default the last 5% of `path`, at most 256 rows |
| | `cache_dir` | `.cache/prepared` | where prepared parquet files are written |
| | `max_prompt_length` | `512` | |
| | `max_response_length` | `512` | |
| | `train_batch_size` | `8` | global batch (per rollout) |
| | `system_prompt` / `system_prompt_file` | `null` | added to every `.jsonl` prompt without its own system message |
| `lora` | `rank` / `alpha` | `32` / `64` | MoE: per-expert rank = `r / active_experts` (warns if not divisible) |
| | `target_modules` | `all-linear-and-embedding` | string or list |
| | `modules_to_save` | `[]` | extra modules trained in full, not as LoRA |
| | `merge` / `sync_mode` | `false` / `default` | Gemma fast→`merge=false` |
| | `expert_rank` / `shared_expert_rank` | `null`→`r/y` | overrides MoE split |
| `rollout` | `engine` | `sglang` | the only supported rollout engine |
| | `tensor_parallel_size` | `2` | must be ≤`n_gpus_per_node`; Gemma requires 8 |
| | `gpu_memory_utilization` | `0.70` | |
| | `n` | `4` | rollouts per prompt |
| | `temperature` / `top_p` / `top_k` | `1.0` / `1.0` / `-1` | |
| | `enforce_eager` / `layered_summon` | `false` / `false` | |
| | `attention_backend` | `triton` | Olmo3 needs `flashinfer` |
| `algorithm` | `adv_estimator` | `grpo` | |
| | `use_kl_loss` / `kl_loss_coef` / `kl_loss_type` | `true` / `0.001` / `low_var_kl` | |
| `actor` | `learning_rate` | `3e-5` | -> `actor.optim.lr` |
| | `weight_decay` | `0.01` | -> `actor.optim.weight_decay` |
| | `lr_scheduler_type` | `constant` | `constant` or `cosine` |
| | `warmup_steps` | `0` | -> `lr_warmup_steps`; if 0 and `warmup_ratio>0` uses ratio |
| | `warmup_ratio` | `0.0` | -> `lr_warmup_steps_ratio` |
| | `min_lr` / `min_lr_ratio` | `null` / `0.0` | `min_lr` auto-computes `min_lr_ratio=min_lr/lr` for cosine |
| | `betas` | `[0.9,0.999]` | -> `actor.optim.betas` |
| | `total_training_steps` | `null` | -> `actor.optim.total_training_steps`; defaults to `training.max_steps` |
| | `ppo_mini_batch_size` / `ppo_micro_batch_size_per_gpu` | `16` / `1` | |
| | `grad_clip` | `1.0` | -> `optim.clip_grad` + `actor.grad_clip` |
| | `fsdp_strategy` | `fsdp` | `fsdp2` needs `GRPO_ENABLE_FSDP2=1` (dense only); Gemma auto-forces `fsdp` |
| | `freeze_vision_tower` | `false` | |
| | `reshard_after_forward` | `true` | -> `actor.fsdp_config.reshard_after_forward`; `false` keeps params gathered between forward and backward (faster, more memory) |
| `training` | `output_dir` | — | `default_local_dir` |
| | `total_epochs` | `1` | |
| | `max_steps` | `null` | -> `trainer.total_training_steps` |
| | `save_freq` / `test_freq` | `50` / `-1` | `-1` disables |
| | `val_before_train` / `log_val_generations` | `false` / `2` | |
| `distributed` | `nnodes` / `n_gpus_per_node` / `nccl_timeout` | `1` / `8` / `3600` | |
| `logging` | `wandb_enabled` | `false` | enables `trainer.logger=["console","wandb"]` |
| | `wandb_project` | `grpo-lib` | -> `trainer.project_name` + `WANDB_PROJECT` |
| | `wandb_entity` / `wandb_run_name` / `wandb_tags` | `null` | -> `WANDB_ENTITY`/`WANDB_NAME`/`WANDB_TAGS` |
| | `wandb_mode` | `online` | `online`/`offline`/`disabled` -> `WANDB_MODE`/`WANDB_DISABLED` |
| | `wandb_api_key` | `null` | sets `WANDB_API_KEY` |
| | `metrics_jsonl` / `log_interval` | `true` / `1` | `metrics_jsonl`: file logger -> `<output_dir>/metrics.jsonl` (an existing file is rotated to `metrics.<n>.jsonl`, never truncated); `false` drops it |
| `reward` | `path` / `name` / `use_transcript` | — | file must exist |


## Data

One JSON object per line. The prompt is read from `prompt`, `question`, `problem` or `messages`, and
the answer from `answer`, `ground_truth` or `solution`. `data_source` and `ability` are optional. All
other fields are available to the reward in `extra_info`.

A directory in verl's parquet format also works, for data that is already prepared. Each row needs
`prompt`, `data_source`, `reward_model.ground_truth` and `extra_info`. Copy the prompt into
`extra_info.prompt` if the reward reads the transcript.

If neither is set, a 10-row arithmetic smoke set is used.

## Model weights

`model.path`, if set, is used as is. Otherwise a registry key resolves to
`$GRPO_WEIGHTS_DIR/<name>`, then to a complete snapshot in the Hugging Face cache, then to the Hub
repo id.

## MoE LoRA rank

Each token visits `y` experts, so the per-expert rank defaults to `rank / y`. This keeps the active
adapter capacity per token equal to `rank`. Override it with `lora.expert_rank` and
`lora.shared_expert_rank`.

## Small models

Qwen3 up to 4B and Llama 3.2 use one matrix for the embedding and the LM head. For these, the default LoRA
targets leave that matrix out and cover all other linear layers.

## Runtime switches

Environment variables that start with `GRPO_` are forwarded to every Ray worker. The main ones:

| Variable | Default | Effect |
|---|---|---|
| `GRPO_ROLLOUT_LOG_PROBS` | off | compare trainer and rollout probabilities (see [checking a run](patches.md#checking-a-run)) |
| `GRPO_PACKED_LINEAR_ATTN_FIX` | `1` | sequence boundaries for packed linear attention |
| `GRPO_DETERMINISTIC_BUFFER_ORDER` | `1` | same buffer order on every rank |
| `GRPO_DYNAMIC_BSZ_SYNC` | `1` | same micro-batch count on every rank |
| `GRPO_IPC_COLLECT` | `1` | free the weight-sync payload after each step |
| `GRPO_LORA_FAST_COLLECT` | `1` | gather only LoRA shards for weight sync |
| `GRPO_LORA_SYNC_BASE_EMBED` | `0` | `1` also sends the frozen embedding and LM head |
| `GRPO_MOE_FAST_SYNC` | `1` | in-place CUDA-IPC sync for single-node MoE |
| `GRPO_LORA_BACKEND` | `triton` (MoE) | SGLang LoRA kernel |
| `GRPO_SGLANG_MEMORY_SAVER` | `1` | free the engine's KV cache during the update |
| `GRPO_FUSED_LORA_LOGPROBS` | `1` (dense Qwen3) | log-probs without materializing logits |
| `GRPO_SKIP_OLD_LOGPROB` | `1` | skip the redundant pass when on-policy; entropy is then logged as NaN |
| `GRPO_LORA_ONLY_CKPT` | `1` | save adapter tensors only |
| `GRPO_ENABLE_FSDP2` | off | allow `actor.fsdp_strategy: fsdp2` for dense models |
| `GRPO_GROUPED_EXPERT_LORA` | `0` | grouped-GEMM expert LoRA (no end-to-end gain measured) |
| `GRPO_MEM_DEBUG` | off | GPU memory per phase |

## Known limits

- The linear and cosine length penalties count whitespace-separated words, while
  `max_response_length` counts tokens. Calibrate `length_penalty.coef` with that in mind.
