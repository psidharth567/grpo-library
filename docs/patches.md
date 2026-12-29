# Patches

The library builds on pinned versions of verl and SGLang and changes them in three places. The Docker
image applies all of them for you.

| Where | What | Applied by |
|---|---|---|
| [`src/grpo_library/patches/`](../src/grpo_library/patches) | runtime patches for verl, PEFT and Transformers | every Ray worker, at start |
| [`patches/`](../patches) | source patches for verl | `scripts/setup_verl_patched.sh` |
| [`docker/sglang-moe-lora.patch`](../docker/sglang-moe-lora.patch) | LoRA support in SGLang 0.5.12 | `scripts/setup_sglang_patched.sh` |

The sections below list the runtime patches. Each is on by default and has an off switch.

## Correct log-probs

| Problem | Fix | Off switch |
|---|---|---|
| Packed sequences leak recurrent state into each other in Qwen3.5 and Qwen3-Next style models, because linear-attention layers never receive the sequence boundaries | `packed_linear_attn.py` passes them | `GRPO_PACKED_LINEAR_ATTN_FIX=0` |
| Some ranks train with the wrong RoPE table on Gemma 4. The model registers buffers in `set` order, which differs between processes, and FSDP broadcasts buffers by position | `deterministic_buffers.py` sorts them by name | `GRPO_DETERMINISTIC_BUFFER_ORDER=0` |
| Weight sync skips adapters on root-level modules of Gemma 4 E2B and E4B | `layered_lora_complete.py` adds them | `GRPO_LAYERED_LORA_COMPLETE=0` |

## Hangs and leaks

| Problem | Fix | Off switch |
|---|---|---|
| With dynamic batch sizes, one rank can run an extra micro-batch and wait forever for the others | `dynamic_bsz_sync.py` agrees on the count | `GRPO_DYNAMIC_BSZ_SYNC=0` |
| Each weight sync leaks its payload on the GPU when several engine ranks read it (2.5 GiB per step on Qwen3-8B) | `ipc_collect.py` frees it once all readers are done | `GRPO_IPC_COLLECT=0` |

## Speed and memory

| Change | Module | Off switch |
|---|---|---|
| Leave the frozen embedding and LM head out of weight sync | `lora_payload.py` | `GRPO_LORA_SYNC_BASE_EMBED=1` |
| Gather only LoRA shards. The first call checks itself against verl's method | `lora_fast_collect.py` | `GRPO_LORA_FAST_COLLECT=0` |
| Empty the CUDA cache once per sync, not twice | `empty_cache.py` | `GRPO_EMPTY_CACHE_RETRIES=3` |
| Skip the `old_log_prob` pass when its result is discarded | `on_policy.py` | `GRPO_SKIP_OLD_LOGPROB=0` |
| Compute log-probs without storing full logits (dense Qwen3) | `fused_lora_logprobs.py` | `GRPO_FUSED_LORA_LOGPROBS=0` |
| Save only adapter tensors in checkpoints | `lora_ckpt.py` | `GRPO_LORA_ONLY_CKPT=0` |

## SGLang

Dense Qwen3, Llama and OLMo models use SGLang as released, with two small fixes for GPU memory. For the other models, the
image has a second, patched copy, chosen by `GRPO_ENV=moe`. `scripts/run.sh` sets this from the model
name. The patch adds:

- LoRA on MoE experts, with their own rank
- LoRA on Qwen3.5's linear-attention layers and on Gemma 4's embeddings and per-layer inputs
- in-place adapter updates through GPU memory
- fixes for memory use when long requests are paused and resumed

It is written against `sglang==0.5.12.post1` and has to be updated for other versions.

## Checking a run

`GRPO_ROLLOUT_LOG_PROBS=1` makes SGLang return the probability of every sampled token. The trainer
then logs `training/rollout_probs_diff_mean`, the average difference from its own value for the same
tokens. Both sides run the same model, so it should be close to zero.

| Value | Meaning |
|---|---|
| 0.003 to 0.006 | normal for bf16 |
| 0.03 or more at step 1 | the trainer or engine computes the model incorrectly |
| rising over steps | the adapter is not served as it was trained |

Use it after changing a model, an attention kernel, packing or weight sync. It adds a log-prob pass
to each step, so leave it off otherwise.
