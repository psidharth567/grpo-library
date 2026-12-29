# Changelog

## 0.2.0 (unreleased)

First standalone release.

### Added
- JSONL datasets, with an optional validation file.
- `grpo-lib train --dry-run` to check a config and dataset without a GPU.
- `scripts/build.sh` and `scripts/run.sh`, and an end-to-end example in `examples/quickstart/`.
- The image builds from this repository alone. SGLang changes for MoE, Gemma 4 and Qwen3.5 are applied from
  `docker/sglang-moe-lora.patch`.
- Models: Qwen3 0.6B, 1.7B and 4B, Llama 3.2 1B and 3B, and Llama 3.1 8B.
- `config-1gpu.yaml` and `config-small.yaml` in `examples/quickstart/`, for one 80 GB GPU and one consumer GPU.

### Changed
- Training dependencies moved to the `train` extra.
- Configuration errors print one line. `GRPO_DEBUG=1` shows the traceback.
- Model weights are found through `GRPO_WEIGHTS_DIR` or the Hugging Face cache.

### Fixed
- The image recognizes NVIDIA's open kernel driver, so CUDA starts on it.
- An engine is never given more GPUs than the node has. Single-GPU configs used to request two.
- A missing dataset is an error. It used to train on the built-in smoke set.
- Rewards passed as Python functions work, and `extra_config` is validated.
- Setting `lora.expert_rank` by hand no longer crashes the launcher.

### Removed
- The unfinished DPO entry point. Use finetune-library for DPO.
