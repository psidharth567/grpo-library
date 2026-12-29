# Performance

Measured on one node with 8x H100 80 GB, as means over warm steps. "Before" is an earlier version of
this library, not stock verl.

## Step time

32 prompts x 8 samples, responses up to 1,024 tokens, gradient checkpointing:

| Model | Before | Now |
|---|---:|---:|
| Qwen3-8B | 27.6 s | 18.8 s |
| Gemma4-26B-A4B | 74.9 s | 48.0 s |
| Qwen3.5-35B-A3B | 138 s | 75 s |

Most of this came from capturing CUDA graphs for batch sizes up to 256 instead of 64. Later weight-sync
work took a similar Qwen3-8B run from 21.1 s to 13.6 s per step.

## Weight sync, Qwen3-8B

| Version | Payload | Time per step |
|---|---:|---:|
| verl's default path | 2,684 MB | 11.1 s |
| without the frozen embedding and LM head | 195 MB | 6.8 s |
| gathering only LoRA shards | 195 MB | 3.8 s |
| emptying the cache once | 195 MB | 3.3 s |

## Memory

| Change | Effect |
|---|---|
| The engine frees its KV cache during the update | Qwen3.8-27B: 40.6 → 20.8 GiB held by the engine |
| Fused log-probs | Qwen3-8B: peak 28 → 19 GB |
| Adapter-only checkpoints | Gemma4-26B: 51 → 1.4 GB on disk |

## Tuning

1. Raise `rollout.gpu_memory_utilization` until weight sync or the update runs out of memory, then
   step back. Generation is usually limited by KV cache.
2. Use `actor.enable_gradient_checkpointing: true` for responses of 1,024 tokens or more.
3. `actor.ppo_max_token_len_per_gpu` trades memory for speed in the update. Gemma 4 needs 8192 or
   less because of its large vocabulary.

To measure a config, `benchmarks/run_phase_bench.sh <name> <config> [qwen|moe]` runs a few steps and
writes the time of each phase to `phases.json`.
