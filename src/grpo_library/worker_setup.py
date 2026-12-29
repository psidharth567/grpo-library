"""Ray worker entry hook: apply runtime patches before verl imports."""

from __future__ import annotations

import os


def _ensure_alloc_conf() -> None:
    import os

    # Reduce fragmentation that caused 14B/32B OOM at collect_lora_params redistribute
    cur = os.environ.get("PYTORCH_ALLOC_CONF", "")
    if "expandable_segments" not in cur:
        os.environ["PYTORCH_ALLOC_CONF"] = (
            cur + ",expandable_segments:True" if cur else "expandable_segments:True"
        )
    # Also set legacy for older torch
    cur2 = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments" not in cur2:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = (
            cur2 + ",expandable_segments:True" if cur2 else "expandable_segments:True"
        )


def _sanitize_gpu_env() -> None:
    # Slurm may inject ROCR_VISIBLE_DEVICES; verl rejects it when Ray sets CUDA_VISIBLE_DEVICES.
    os.environ.pop("ROCR_VISIBLE_DEVICES", None)
    os.environ.pop("HIP_VISIBLE_DEVICES", None)


def apply_worker_patches() -> None:
    _ensure_alloc_conf()
    _sanitize_gpu_env()
    from grpo_library.gemma_env import apply_gemma_pythonpath
    from grpo_library.patches.apply import apply_all_patches
    from grpo_library.patches.fsdp import apply_fsdp_patches
    from grpo_library.patches.fused_lora_logprobs import install_fused_lora_logprobs
    from grpo_library.patches.perf import apply_perf_patches
    from grpo_library.patches.gemma4_fast_sync import install_verl_gemma4_fast_sync
    from grpo_library.patches.grouped_expert_lora import install_grouped_expert_lora
    from grpo_library.patches.lora_ckpt import install_lora_only_checkpoint
    from grpo_library.patches.on_policy import install_on_policy_skip
    from grpo_library.patches.packed_linear_attn import install_packed_linear_attn_fix
    from grpo_library.patches.deterministic_buffers import install_deterministic_buffer_order
    from grpo_library.patches.dynamic_bsz_sync import install_dynamic_bsz_sync
    from grpo_library.patches.slow_sync import apply_slow_sync_patches
    from grpo_library.patches.transformers_compat import apply_transformers_compat_patches
    from grpo_library.patches.sglang_sleep import install_sglang_sleep_patches
    from grpo_library.patches.uw_profile import apply_update_weights_profiling
    from grpo_library.patches.mem_debug import install_mem_debug
    from grpo_library.patches.ipc_collect import install_ipc_collect
    from grpo_library.patches.lora_payload import install_lora_payload_filter
    from grpo_library.patches.lora_fast_collect import install_lora_fast_collect
    from grpo_library.patches.empty_cache import install_single_round_empty_cache

    apply_gemma_pythonpath()
    apply_perf_patches()
    apply_all_patches()
    apply_fsdp_patches()
    install_grouped_expert_lora()
    # Opt-in (GRPO_FUSED_LORA_LOGPROBS=1): LoRA-aware fused lm_head log-prob/entropy.
    # Must precede model build (verl's apply_monkey_patch picks the forward then).
    install_fused_lora_logprobs()
    install_lora_only_checkpoint()
    # Qwen3.5/Qwen3-Next GatedDeltaNet: keep packed (remove-padding) sequences separate.
    install_packed_linear_attn_fix()
    # Gemma4 RoPE buffers are registered in set order (per-process hash seed); FSDP
    # sync_module_states broadcasts buffers positionally -> must be identical on all ranks.
    install_deterministic_buffer_order()
    # RayPPOTrainer.fit runs inside the TaskRunner actor, not the driver, so
    # trainer-side patches must be installed here (the Ray setup hook).
    install_on_policy_skip()
    install_dynamic_bsz_sync()
    install_verl_gemma4_fast_sync()
    apply_slow_sync_patches()
    apply_transformers_compat_patches()
    install_sglang_sleep_patches()
    # Adapter-only LoRA sync without the frozen base embed/lm_head (GRPO_LORA_SYNC_BASE_EMBED=1 restores).
    # Before the profiler so its collect timing covers it.
    install_lora_payload_filter()
    # FSDP1 adapter-only sync: all-gather only the LoRA shards, not the whole model (GRPO_LORA_FAST_COLLECT=0 disables).
    install_lora_fast_collect()
    # rollout_mode's aggressive_empty_cache: one gc+empty_cache round, not a pointless retry (GRPO_EMPTY_CACHE_RETRIES=3 restores).
    install_single_round_empty_cache()
    apply_update_weights_profiling()
    # Free CUDA-IPC-shared LoRA sync tensors each step (else +payload GiB/step on
    # infer-TP rank 0). Outermost update_weights wrapper. GRPO_IPC_COLLECT=0 disables.
    install_ipc_collect()
    # Opt-in (GRPO_MEM_DEBUG=1): per-phase GPU memory + live-tensor census.
    install_mem_debug()
