"""Build verl Hydra overrides and launch GRPO training."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

from grpo_library.config import ExperimentConfig, dump_resolved_config
from grpo_library.data import prepare_from_config
from grpo_library.patches.apply import apply_all_patches, install_sitecustomize
from grpo_library.registry import resolve_model, resolve_model_path


def _lora_targets(config: ExperimentConfig) -> str | list[str]:
    """LoRA targets, without the embedding and LM head for models where the two are tied.

    An adapter on a shared matrix would have to be applied identically by the trainer and by
    SGLang's released LoRA code, which treats them as separate modules.
    """
    targets = config.lora.target_modules
    spec = resolve_model(config.model.name)
    if spec is not None and spec.tied_embeddings and targets == "all-linear-and-embedding":
        return "all-linear"
    return targets


def _fmt_target_modules(value: str | list[str]) -> str:
    if isinstance(value, str):
        return value
    return "[" + ",".join(value) + "]"


def _logger_config(config: ExperimentConfig) -> str:
    # "file" writes every step to <output_dir>/metrics.jsonl (VERL_FILE_LOGGER_PATH,
    # set in run_training). Console lines alone are unreliable: the TaskRunner's
    # stdout for the final step is lost when the driver shuts Ray down.
    # logging.metrics_jsonl: false drops the file logger (default true).
    loggers = ["console"] + (["file"] if getattr(config.logging, "metrics_jsonl", True) else [])
    if config.logging.wandb_mode != "disabled" and (
        config.logging.wandb_enabled
        or os.environ.get("WANDB_API_KEY")
        or os.environ.get("WANDB_BASE_URL")
    ):
        loggers.append("wandb")
    return "[" + ",".join(f'"{x}"' for x in loggers) + "]"


def _is_moe_model(model_key: str, model_path: str) -> bool:
    key = model_key.lower()
    path = model_path.lower()
    env = __import__("os").environ.get("GRPO_ENV", "").lower().strip()
    if env in ("moe", "gemma"):
        return True
    if "gemma" in key or "gemma-4" in path or "gemma4" in key:
        return True
    if (
        "moe" in key
        or "moe" in path
        or "a3b" in key
        or "a3b" in path
        or "a4b" in key
        or "a4b" in path
    ):
        return True
    return False


def _is_gemma_model(model_key: str, model_path: str) -> bool:
    return _is_moe_model(model_key, model_path)


def _resolve_training_attn(config, model_path: str) -> str:
    variant = os.environ.get("GRPO_ATTENTION_VARIANT", "").lower().strip()
    if variant in ("triton", "baseline", "sdpa", "flash_attention_2", "fa2"):
        return "flash_attention_2" if "gemma" not in variant else "sdpa"
    if variant == "sdpa":
        return "sdpa"
    fa3_env = os.environ.get("GRPO_FA3", "").lower().strip() in ("1", "true", "yes")
    fa3_cfg = getattr(config.rollout, "attention_backend", "triton") == "fa3"
    fa3_variant = variant in ("fa3", "fa3+flashinfer", "fa3_flashinfer", "combined")
    disable_fa3 = os.environ.get("GRPO_DISABLE_FA3", "").lower().strip() in ("1", "true", "yes")
    if not disable_fa3 and (fa3_cfg or fa3_env or fa3_variant):
        avail = None
        try:
            import importlib.util

            avail = importlib.util.find_spec("flash_attn_3") is not None
        except Exception:
            avail = False
        if avail:
            try:
                __import__("flash_attn_3")
                return "flash_attention_3"
            except Exception:
                pass
            return "flash_attention_3"
        else:
            import warnings as _w

            _w.warn(
                "FA3 requested but flash_attn_3 not available; falling back to flash_attention_2 (535 driver may need cuda-compat-12-8)"
            )
            return "flash_attention_2"
    is_moe = _is_moe_model(config.model.name, model_path)
    if is_moe:
        # MoE (gemma4/qwen35-a3b) has head_dim 512 (global_head_dim) -> FA2 varlen 256 limit.
        # Default to sdpa for correctness; FA3 only if explicitly requested via GRPO_FA3/variant/cfg.
        if not disable_fa3 and (fa3_env or fa3_cfg or fa3_variant):
            try:
                import importlib.util

                if importlib.util.find_spec("flash_attn_3") is not None:
                    try:
                        __import__("flash_attn_3")
                        return "flash_attention_3"
                    except Exception:
                        return "flash_attention_3"
            except Exception:
                pass
            return "flash_attention_3"
        return "sdpa"
    if disable_fa3:
        return "flash_attention_2"
    try:
        import importlib.util

        if importlib.util.find_spec("flash_attn_3") is not None:
            try:
                __import__("flash_attn_3")
                return "flash_attention_3"
            except Exception:
                return "flash_attention_2"
        else:
            return "flash_attention_2"
    except Exception:
        return "flash_attention_2"


def _resolve_rollout_backend(config) -> str:
    # Opt-in FA3 rollout for A/B (GRPO_FORCE_FA3_ROLLOUT=1). Untested on the
    # MoE+EP8+GDN stack, so it stays off unless explicitly requested and
    # flash_attn_3 imports cleanly; otherwise fall through to the default.
    try:
        if os.environ.get("GRPO_FORCE_FA3_ROLLOUT", "").lower().strip() in ("1", "true", "yes"):
            import importlib.util as _ilu

            if _ilu.find_spec("flash_attn_3") is not None:
                try:
                    __import__("flash_attn_3")
                    return "fa3"
                except Exception:
                    pass
    except Exception:
        pass
    try:
        _is_moe = _is_moe_model(config.model.name, config.model.path or "")
        if _is_moe:
            if os.environ.get("GRPO_FORCE_FLASHINFER_MOE", "").lower().strip() not in (
                "1",
                "true",
                "yes",
            ):
                return "triton"
    except Exception:
        pass
    variant = os.environ.get("GRPO_ATTENTION_VARIANT", "").lower().strip()
    if variant in ("triton", "baseline"):
        return "triton"
    if variant in ("sdpa",):
        return "triton"
    disable_flashinfer = os.environ.get("GRPO_DISABLE_FLASHINFER", "").lower().strip() in (
        "1",
        "true",
        "yes",
    )
    flashinfer_env = os.environ.get("GRPO_FLASHINFER", "").lower().strip() in ("1", "true", "yes")
    backend = getattr(config.rollout, "attention_backend", "triton")
    if backend == "fa3":
        backend = "triton"
    flashinfer_variant = variant in ("flashinfer", "fa3+flashinfer", "fa3_flashinfer", "combined")
    flashinfer_cfg = getattr(config.rollout, "attention_backend", "triton") == "flashinfer"
    if not disable_flashinfer and (flashinfer_cfg or flashinfer_env or flashinfer_variant):
        try:
            import importlib.util

            if importlib.util.find_spec("flashinfer") is not None:
                try:
                    __import__("flashinfer")
                    return "flashinfer"
                except Exception:
                    return "flashinfer"
            else:
                import warnings as _w2

                _w2.warn(
                    "FlashInfer requested but flashinfer not available; falling back to triton"
                )
                return "triton" if backend == "flashinfer" else backend
        except Exception:
            return backend
    if disable_flashinfer:
        if backend in ("triton", "flashinfer"):
            return backend
        return "triton"
    try:
        import importlib.util

        if importlib.util.find_spec("flashinfer") is not None:
            try:
                __import__("flashinfer")
                return "flashinfer"
            except Exception:
                pass
            return "flashinfer"
        else:
            if backend in ("triton", "flashinfer"):
                return backend
            return "triton"
    except Exception:
        if backend in ("triton", "flashinfer"):
            return backend
        return "triton"


def _get_active_experts(model_path: str) -> int | None:
    try:
        cfg_path = Path(model_path) / "config.json"
        if not cfg_path.is_file():
            return None
        data = json.loads(cfg_path.read_text())
        text_cfg = data.get("text_config") or {}
        for key in ("num_experts_per_tok", "top_k_experts", "num_experts_per_token"):
            if key in data and isinstance(data[key], int):
                return int(data[key])
            if key in text_cfg and isinstance(text_cfg[key], int):
                return int(text_cfg[key])
        # also check nested text_config inside data if top-level not found
        if isinstance(text_cfg, dict):
            for v in text_cfg.values():
                if isinstance(v, dict):
                    for key in ("num_experts_per_tok", "top_k_experts"):
                        if key in v and isinstance(v[key], int):
                            return int(v[key])
        return None
    except Exception:
        return None


def _is_dense_config(model_path: str) -> bool:
    """True only if config.json is readable and declares no MoE block / experts."""
    try:
        data = json.loads((Path(model_path) / "config.json").read_text())
    except Exception:
        return False
    for cfg in (data, data.get("text_config") or {}):
        if (
            cfg.get("enable_moe_block")
            or (cfg.get("num_experts") or 0) > 0
            or (cfg.get("num_local_experts") or 0) > 0
        ):
            return False
    return True


def _compute_moe_ranks(config: ExperimentConfig, model_path: str) -> tuple[int, int] | None:
    active = _get_active_experts(model_path)
    if active is None or active <= 0:
        return None
    rank = int(config.lora.rank)
    if rank % active != 0:
        warnings.warn(
            f"MoE rank {rank} not divisible by active experts {active}; per-expert rank will be floor division {rank // active} (remainder {rank % active})"
        )
    per = rank // active
    if per <= 0:
        per = 1
        warnings.warn("Computed per-expert rank 0, clamping to 1")
    return (per, active)


def _lora_serving_overrides(fast_sync: bool) -> list[str]:
    """SGLang LoRA backend / max_loras_per_batch for MoE rollouts (only MoE paths call this).

    Default triton / 2 slots for both sync modes (fast in-place sync needs >= 2 slots).
    Slow sync, 2026-10-01, same node, 100-130-step AIME/MATH runs with resume, vs SGLang's
    csgmv / 8: Qwen3.5-35B EP8 generation -35%, step -14..-20%; Gemma4-26B EP8 generation
    -10..-15%, step -1..-9%; rollout mismatch, KL, entropy and score unchanged window for
    window. GRPO_LORA_BACKEND / GRPO_MAX_LORAS_PER_BATCH override (csgmv / 8 = old default).
    """
    backend = os.environ.get("GRPO_LORA_BACKEND", "").strip() or "triton"
    max_loras = os.environ.get("GRPO_MAX_LORAS_PER_BATCH", "").strip() or "2"
    out = []
    if backend:
        out.append(f"+actor_rollout_ref.rollout.engine_kwargs.sglang.lora_backend={backend}")
    if max_loras:
        out.append(
            f"+actor_rollout_ref.rollout.engine_kwargs.sglang.max_loras_per_batch={int(max_loras)}"
        )
    return out


def _default_sync_is_fast(config: ExperimentConfig) -> bool:
    """``lora.sync_mode: default`` -> fast CUDA-IPC sync for the validated MoE setup.

    Validated 2026-10-01 (Gemma4-26B-A4B and Qwen3.5-35B-A3B, EP8, rollout TP 8 = 8 GPUs on one
    node, SGLang, no-merge LoRA): 100-step AIME/MATH runs with checkpoint resume EXIT 0, rollout
    mismatch / entropy / KL / score within run-to-run spread of slow sync, SGLang LoRA buffers
    bit-identical to a slow reload after fast syncs at steps 101-103 (all ranks),
    update_weights ~30% lower. Anything else (TP < GPUs, multi-node, merge) stays slow.
    GRPO_MOE_FAST_SYNC=0 (or lora.sync_mode: slow) opts out.
    """
    if os.environ.get("GRPO_MOE_FAST_SYNC", "1").strip().lower() in ("0", "false", "no"):
        return False
    try:
        return (
            config.rollout.engine == "sglang"
            and not config.lora.merge
            and int(config.rollout.tensor_parallel_size) == int(config.distributed.n_gpus_per_node)
            and int(getattr(config.distributed, "nnodes", 1) or 1) == 1
        )
    except Exception:
        return False


def _check_multinode_fast_sync(config: ExperimentConfig) -> None:
    """Fast CUDA-IPC LoRA sync sends one flat buffer to every TP rank of an engine from the
    trainer on the same node, so an engine must not span nodes. Multi-node with TP <=
    n_gpus_per_node (one engine per node or several per node) works (2026-10-01, 2x8 H100,
    Qwen3.5-35B EP8); TP > n_gpus_per_node is refused here instead of failing in the workers.
    """
    nnodes = int(getattr(config.distributed, "nnodes", 1) or 1)
    tp = int(config.rollout.tensor_parallel_size)
    gpn = int(config.distributed.n_gpus_per_node)
    fallback = os.environ.get("GRPO_GEMMA_FAST_FALLBACK", "0").lower() in ("1", "true", "yes")
    if nnodes > 1 and tp > gpn and not fallback:  # fallback=1: _gemma_overrides downgrades to slow
        raise ValueError(
            f"lora fast sync needs every rollout TP rank on one node, but tensor_parallel_size={tp} > "
            f"n_gpus_per_node={gpn} with nnodes={nnodes}; use lora.sync_mode: slow"
        )


def _resolve_gemma_sync_mode(config: ExperimentConfig) -> str:
    # YAML/config wins over GEMMA4_LORA_SYNC_MODE. "default" -> fast for the validated MoE
    # setup (_default_sync_is_fast), else slow no-merge.
    if config.lora.sync_mode == "fast":
        return "fast"
    if config.lora.sync_mode == "slow":
        return "slow"
    if config.lora.sync_mode == "default":
        return "fast" if _default_sync_is_fast(config) else "slow"
    if config.rollout.lora_fast_sync:
        return "fast"
    env_mode = os.environ.get("GEMMA4_LORA_SYNC_MODE", "").strip().lower()
    if env_mode in ("fast", "slow"):
        return env_mode
    return "slow"


def _validate_gemma_config(config: ExperimentConfig) -> None:
    is_gemma = _is_gemma_model(config.model.name, config.model.path or "")
    if is_gemma:
        if config.actor.fsdp_strategy == "fsdp2":
            warnings.warn(
                "Gemma-4 MoE requires FSDP1 (fsdp) with use_orig_params; overriding fsdp2 -> fsdp."
            )
        if config.rollout.tensor_parallel_size == 8 and config.distributed.n_gpus_per_node != 8:
            warnings.warn(
                f"Gemma TP=8 expects 8 GPUs/node, got n_gpus_per_node={config.distributed.n_gpus_per_node}"
            )
        if config.lora.expert_rank is None or config.lora.shared_expert_rank is None:
            warnings.warn("Gemma MoE expert_rank/shared_expert_rank should be set (default 4).")


def _bf16_fsdp_overrides() -> list[str]:
    """bf16 base + mixed precision for FSDP trainable/frozen uniformity.

    PEFT creates adapters in fp32 (autocast off) and the vendored bf16-only
    invariant casts trainables to bf16. Without a bf16 base, frozen params
    stay fp32 and FSDP flatten fails (dense path hit this). Applies to MoE
    and dense alike.
    """
    return [
        "actor_rollout_ref.actor.fsdp_config.model_dtype=bf16",
        "actor_rollout_ref.actor.fsdp_config.dtype=bfloat16",
        "+actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype=bf16",
        "+actor_rollout_ref.actor.fsdp_config.mixed_precision.reduce_dtype=bf16",
        "+actor_rollout_ref.actor.fsdp_config.mixed_precision.buffer_dtype=bf16",
        "actor_rollout_ref.ref.fsdp_config.model_dtype=bf16",
        "actor_rollout_ref.ref.fsdp_config.dtype=bfloat16",
        "+actor_rollout_ref.ref.fsdp_config.mixed_precision.param_dtype=bf16",
        "+actor_rollout_ref.ref.fsdp_config.mixed_precision.reduce_dtype=bf16",
        "+actor_rollout_ref.ref.fsdp_config.mixed_precision.buffer_dtype=bf16",
        "actor_rollout_ref.rollout.dtype=bfloat16",
    ]


def _rollout_graph_overrides(config) -> list[str]:
    """Cuda-graph + page-size caps for ALL models (was MoE-only).

    Without a cap, sglang captures up to bs=512 and OOMs the rollout (seen
    on dense Qwen3-8B). Capturing above bs=1 crashes with SGLang custom
    allreduce on this image (cudaIpcGetMemHandle invalid-arg), so graphs>1
    require GRPO_DISABLE_CUSTOM_ALL_REDUCE=1 (NCCL captures bs<=32 cleanly;
    Gemma cold gen -44%). Page size is left at the SGLang default (no
    GRPO_PAGE_SIZE override on this path). Returns Hydra overrides.
    """
    import os as _os2

    out: list[str] = []
    _cg_env = _os2.environ.get("GRPO_CUDA_GRAPH_MAX_BS") or _os2.environ.get("GRPO_CUDA_GRAPH_BS")
    if _cg_env:
        try:
            object.__setattr__(config.rollout, "cuda_graph_max_bs", int(_cg_env))
        except (TypeError, ValueError):
            pass
    _ps_env = _os2.environ.get("GRPO_PAGE_SIZE") or _os2.environ.get("SGLANG_PAGE_SIZE")
    if _ps_env:
        try:
            out.append(f"+actor_rollout_ref.rollout.engine_kwargs.sglang.page_size={int(_ps_env)}")
        except Exception:
            pass
    if config.rollout.cuda_graph_max_bs is not None:
        out.append(
            f"+actor_rollout_ref.rollout.engine_kwargs.sglang.cuda_graph_max_bs={config.rollout.cuda_graph_max_bs}"
        )
    try:
        needed = int(config.data.train_batch_size) * int(config.rollout.n)
        base = (
            int(config.rollout.cuda_graph_max_bs)
            if config.rollout.cuda_graph_max_bs is not None
            else needed
        )
        if _os2.environ.get("GRPO_CUDA_GRAPH_MAX_BS") == "1" or base == 1:
            capture_sizes = [1]
        else:
            candidates = {
                1,
                2,
                4,
                8,
                16,
                32,
                needed,
                max(1, needed // 2),
                min(64, needed * 2),
                base,
            }
            # Decode batches above the largest captured size run eagerly (very slow
            # for MoE); allow up to 256 so production concurrency (batch*n) is covered.
            capture_sizes = sorted(s for s in candidates if 1 <= s <= 256)
        out.append(f"+actor_rollout_ref.rollout.engine_kwargs.sglang.cuda_graph_bs={capture_sizes}")
        if max(capture_sizes) != base:
            out.append(
                f"++actor_rollout_ref.rollout.engine_kwargs.sglang.cuda_graph_max_bs={max(capture_sizes)}"
            )
    except Exception:
        pass
    return out


def _is_ep_requested(rollout) -> bool:
    """Whether expert-parallel rollout overrides apply.

    GRPO_ENABLE_EP=1 (or the config's enable_expert_parallel / an
    expert_parallel_size>1) is the on-switch. GRPO_EP_SIZE alone is only a
    size parameter: treating it as a switch forced dp=2 + ep_size=8 engine
    kwargs onto dense models, whose TP servers then died at init with
    "CUDA error: invalid device ordinal".
    """
    import os as _os3

    if _os3.environ.get("GRPO_ENABLE_EP", "").lower().strip() in ("1", "true", "yes"):
        return True
    try:
        if bool(getattr(rollout, "enable_expert_parallel", False)):
            return True
        if int(getattr(rollout, "expert_parallel_size", 1) or 1) > 1:
            return True
    except (TypeError, ValueError):
        pass
    return False


def _gemma_overrides(config: ExperimentConfig, model_path: str) -> list[str]:
    # --- auto-clamp micro batch to satisfy verl DP divisibility (normalized mini % micro ==0) ---
    # verl normalizes: mini *= rollout.n, then //= world_size (n_gpus*nnodes//ulysses).
    _world = max(
        1, config.distributed.n_gpus_per_node * max(1, getattr(config.distributed, "nnodes", 1))
    )
    _ulysses = max(1, getattr(config.actor, "ulysses_sequence_parallel_size", 1))
    _world = max(1, _world // _ulysses)
    _norm_mini = config.actor.ppo_mini_batch_size * max(1, config.rollout.n) // _world
    _effective_micro = config.actor.ppo_micro_batch_size_per_gpu
    if _effective_micro > _norm_mini or _norm_mini % _effective_micro != 0:
        for _cand in range(min(_effective_micro, _norm_mini), 0, -1):
            if _norm_mini % _cand == 0:
                _effective_micro = _cand
                break
    # ---

    overrides: list[str] = []
    sync_mode = _resolve_gemma_sync_mode(config)
    fast_sync = sync_mode == "fast"
    if fast_sync:
        _check_multinode_fast_sync(config)
    lora_merge = False if fast_sync else config.lora.merge

    overrides.extend(
        [
            f"+actor_rollout_ref.model.lora.merge={str(lora_merge).lower()}",
            f"+actor_rollout_ref.model.lora.sync_mode={sync_mode}",
            "actor_rollout_ref.model.target_modules=all-linear-and-embedding",
            "+actor_rollout_ref.model.target_parameters=null",
            "actor_rollout_ref.model.use_remove_padding=True",
            f"+actor_rollout_ref.model.use_torch_compile={str(config.actor.use_torch_compile).lower()}",
            "actor_rollout_ref.model.use_shm=False",
            # Validated path: FSDP1 + use_orig_params for Gemma-4 MoE LoRA.
            "actor_rollout_ref.actor.strategy=fsdp",
            "actor_rollout_ref.actor.fsdp_config.use_orig_params=true",
            "actor_rollout_ref.ref.fsdp_config.use_orig_params=true",
            "actor_rollout_ref.actor.fsdp_config.model_dtype=bf16",
            "actor_rollout_ref.actor.fsdp_config.dtype=bfloat16",
            "+actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype=bf16",
            "+actor_rollout_ref.actor.fsdp_config.mixed_precision.reduce_dtype=bf16",
            "+actor_rollout_ref.actor.fsdp_config.mixed_precision.buffer_dtype=bf16",
            "actor_rollout_ref.ref.fsdp_config.model_dtype=bf16",
            "actor_rollout_ref.ref.fsdp_config.dtype=bfloat16",
            "+actor_rollout_ref.ref.fsdp_config.mixed_precision.param_dtype=bf16",
            "+actor_rollout_ref.ref.fsdp_config.mixed_precision.reduce_dtype=bf16",
            "+actor_rollout_ref.ref.fsdp_config.mixed_precision.buffer_dtype=bf16",
            "actor_rollout_ref.rollout.dtype=bfloat16",
        ]
    )

    # No exclude: all parameters get LoRA (user requirement)
    # Compute MoE per-expert rank as r // active_experts
    computed = _compute_moe_ranks(config, model_path)
    if computed is not None:
        per_rank, active = computed
        expert_rank = config.lora.expert_rank if config.lora.expert_rank is not None else per_rank
        shared_rank = (
            config.lora.shared_expert_rank
            if config.lora.shared_expert_rank is not None
            else per_rank
        )
        # if manually set differs from computed, warn
        if config.lora.expert_rank is not None and config.lora.expert_rank != per_rank:
            warnings.warn(
                f"Gemma expert_rank {config.lora.expert_rank} != computed per-expert {per_rank} (r={config.lora.rank} y={active})"
            )
        if (
            config.lora.shared_expert_rank is not None
            and config.lora.shared_expert_rank != per_rank
        ):
            warnings.warn(
                f"Gemma shared_expert_rank {config.lora.shared_expert_rank} != computed per-expert {per_rank}"
            )
    elif (
        _is_dense_config(model_path)
        and config.lora.expert_rank is None
        and config.lora.shared_expert_rank is None
    ):
        # Dense Gemma4 (E2B/E4B/31B): no experts, so no per-expert ranks. verl maps shared_expert_rank onto
        # mlp.{gate,up,down}_proj, which would silently train every dense MLP at rank 4 instead of lora.rank.
        expert_rank = shared_rank = None
    else:
        expert_rank = config.lora.expert_rank if config.lora.expert_rank is not None else 4
        shared_rank = (
            config.lora.shared_expert_rank
            if config.lora.shared_expert_rank is not None
            else expert_rank
        )
    if expert_rank is not None:
        overrides.append(f"+actor_rollout_ref.model.lora.expert_rank={expert_rank}")
        overrides.append(f"+actor_rollout_ref.model.lora.shared_expert_rank={shared_rank}")
    # Respect freeze_vision_tower from config instead of forcing True; only enforce if config says True
    # (legacy hard-coded freeze removed; caller will add freeze if needed via build_verl_overrides)

    ensure_tying = config.lora.ensure_weight_tying
    if ensure_tying is None:
        ensure_tying = not fast_sync
    overrides.append(
        f"+actor_rollout_ref.model.lora.ensure_weight_tying={str(ensure_tying).lower()}"
    )

    overrides.extend(_rollout_graph_overrides(config))

    # Auto-fallback: if TP> visible GPUs, optionally downgrade to slow (strict mode keeps fast)
    if fast_sync:
        try:
            tp = int(config.rollout.tensor_parallel_size)
            n_gpus = int(config.distributed.n_gpus_per_node)
            strict = __import__("os").environ.get("GRPO_GEMMA_FAST_STRICT", "1").lower() not in (
                "0",
                "false",
                "no",
            )
            fallback_allowed = __import__("os").environ.get(
                "GRPO_GEMMA_FAST_FALLBACK", "0"
            ).lower() in ("1", "true", "yes")
            if tp > n_gpus:
                msg = f"Fast sync needs TP {tp} <= n_gpus_per_node {n_gpus};"
                if strict and not fallback_allowed:
                    warnings.warn(msg + " strict mode keeps fast (will fail if misconfigured).")
                else:
                    warnings.warn(msg + " falling back to slow.")
                    fast_sync = False
                    sync_mode = "slow"
                    # Slow path stays no-merge (stable default); merge=true would
                    # resend full 35B weights and OOM.
                    lora_merge = False
                    for i, o in enumerate(overrides):
                        if "model.lora.merge" in o:
                            overrides[i] = (
                                f"+actor_rollout_ref.model.lora.merge={str(lora_merge).lower()}"
                            )
                        if "model.lora.sync_mode" in o:
                            overrides[i] = f"+actor_rollout_ref.model.lora.sync_mode={sync_mode}"
                        if "ensure_weight_tying" in o:
                            overrides[i] = "+actor_rollout_ref.model.lora.ensure_weight_tying=true"
        except Exception:
            pass

    if fast_sync:
        overrides.extend(
            [
                "+actor_rollout_ref.rollout.engine_kwargs.sglang.enable_lora_fast_sync=true",
                "+actor_rollout_ref.rollout.engine_kwargs.sglang.lora_fast_sync_transport=cuda_ipc",
                "+actor_rollout_ref.rollout.engine_kwargs.sglang.lora_fast_sync_replacement=inplace",
                "+actor_rollout_ref.rollout.engine_kwargs.sglang.lora_fast_sync_checksum=metadata",
                *_lora_serving_overrides(True),
                f"+actor_rollout_ref.rollout.engine_kwargs.sglang.max_moe_lora_rank={expert_rank}",
            ]
        )
        os.environ.setdefault("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "1")
    else:
        overrides.extend(_lora_serving_overrides(False))

    return overrides


def _adaptive_rollout_config(
    model_name: str, tp: int, gpu: float, n_gpus: int = 8
) -> tuple[int, float]:
    name = (model_name or "").lower()
    import os as _os

    fa3_active = (
        _os.environ.get("GRPO_FA3", "").lower().strip() in ("1", "true", "yes")
        or "fa3" in _os.environ.get("GRPO_ATTENTION_VARIANT", "").lower()
    )
    # Large models need lower gpu util and higher TP to avoid OOM on 8xH100 80GB
    # Heuristic validated on 8xH100 80 GB:
    # qwen3-8b tp2 0.70 ok (60GB), qwen14 tp2 0.70 OOM at weight sync, qwen32/olmo32 tp4 0.70 OOM
    # FA3 has higher training overhead than FA2; cap 8b at 0.60 when FA3 to avoid FSDP summon OOM
    if any(k in name for k in ["32b", "30b", "35b", "olmo"]):
        # 32B needs tp>=4 and gpu<=0.55
        tp = max(tp, 4)
        gpu = min(gpu, 0.50 if fa3_active else 0.55)
        # For olmo 32B specifically prefer tp8 if available to reduce per-GPU shard
        if "olmo" in name and tp < 8 and gpu > 0.50:
            # keep tp4 for olmo to avoid excessive comm, but gpu 0.55 is safe; tp8 optional
            pass
    elif "14b" in name:
        gpu = min(gpu, 0.55 if fa3_active else 0.60)
        tp = max(tp, 2)
    elif "8b" in name:
        gpu = min(gpu, 0.60 if fa3_active else 0.70)
        tp = max(tp, 2)
    # MoE models (gemma 26b, qwen35) already have dedicated configs: keep but clamp gpu
    if "gemma" in name:
        gpu = min(gpu, 0.55)
        # Small dense Gemma4 (E2B/E4B, ~5-8B incl. per-layer embeddings) fits TP 1-4.
        if not any(k in name for k in ("e2b", "e4b")):
            tp = max(tp, 8)
    # The minimums above assume an 8-GPU node; an engine can never use more GPUs than there are.
    return min(tp, n_gpus), gpu


def build_verl_overrides(config: ExperimentConfig) -> list[str]:
    model_path = config.model.path or resolve_model_path(config.model.name, config.model.cache_dir)
    # --- auto-clamp micro batch to satisfy verl DP divisibility ---
    # verl normalizes: mini *= rollout.n, then //= world_size (n_gpus*nnodes//ulysses).
    _world_b = max(
        1, config.distributed.n_gpus_per_node * max(1, getattr(config.distributed, "nnodes", 1))
    )
    _ulysses_b = max(1, getattr(config.actor, "ulysses_sequence_parallel_size", 1))
    _world_b = max(1, _world_b // _ulysses_b)
    _norm_mini_b = config.actor.ppo_mini_batch_size * max(1, config.rollout.n) // _world_b
    _effective_micro = config.actor.ppo_micro_batch_size_per_gpu
    if _effective_micro > _norm_mini_b or _norm_mini_b % _effective_micro != 0:
        for _cand in range(min(_effective_micro, _norm_mini_b), 0, -1):
            if _norm_mini_b % _cand == 0:
                _effective_micro = _cand
                break
    # ---
    if config.actor.use_liger:
        os.environ["GRPO_USE_LIGER"] = "1"
    else:
        os.environ["GRPO_USE_LIGER"] = "0"

    spec = resolve_model(config.model.name)
    model_key = config.model.name.lower()
    is_gemma = _is_gemma_model(model_key, str(model_path))

    train_file, val_file = prepare_from_config(config)

    rollout_engine = config.rollout.engine
    _raw_tp = int(config.rollout.tensor_parallel_size)
    _raw_gpu = float(config.rollout.gpu_memory_utilization)
    # env override allows slight reduction without editing yaml (e.g. GRPO_GPU_UTIL=0.60)
    for _k in ("GRPO_ROLLOUT_GPU_UTIL", "GRPO_GPU_UTIL", "GRPO_ROLLOUT_GPU_MEMORY_UTILIZATION"):
        _v = os.environ.get(_k)
        if _v:
            try:
                _raw_gpu = min(_raw_gpu, float(_v))
            except Exception:
                pass
    tp_size, _gpu = _adaptive_rollout_config(
        config.model.name, _raw_tp, _raw_gpu, int(config.distributed.n_gpus_per_node)
    )
    if tp_size != _raw_tp or abs(_gpu - _raw_gpu) > 1e-6:
        warnings.warn(
            f"Adaptive rollout: {config.model.name} tp {_raw_tp}->{tp_size} gpu {_raw_gpu}->{_gpu} to avoid OOM"
        )
    # Keep config object mutated for downstream checks (optional)
    try:
        object.__setattr__(config.rollout, "tensor_parallel_size", tp_size)
        # final env clamp (slightly reduce requested)
        for _k in ("GRPO_ROLLOUT_GPU_UTIL", "GRPO_GPU_UTIL"):
            _v = os.environ.get(_k)
            if _v:
                try:
                    _gpu = min(_gpu, float(_v))
                except Exception:
                    pass
        object.__setattr__(config.rollout, "gpu_memory_utilization", _gpu)
    except Exception:
        pass

    # Transcript-aware reward wrapping: if user fn expects transcript, wrap via transcript adaptor
    # Also handle length penalty wrapper (linear/cosine) when requested.
    def _resolve_reward_path() -> str:
        raw_path = Path(config.reward.path).resolve()
        want_transcript = bool(getattr(config.reward, "use_transcript", False))
        # Auto-detect signature if not explicitly set
        if not want_transcript:
            try:
                import importlib.util
                import inspect

                spec_imp = importlib.util.spec_from_file_location("_reward_tmp", raw_path)
                mod = importlib.util.module_from_spec(spec_imp)  # type: ignore
                assert spec_imp and spec_imp.loader
                spec_imp.loader.exec_module(mod)  # type: ignore
                fn = getattr(mod, config.reward.name, None)
                if fn is not None:
                    sig = inspect.signature(fn)
                    if any(k in sig.parameters for k in ("transcript", "conversation", "messages")):
                        want_transcript = True
            except Exception:
                pass
        # Determine if we need length penalty wrapping (linear/cosine)
        need_length_wrap = False
        lp = getattr(config.algorithm, "length_penalty", None)
        is_dapo_soft_overlong = getattr(config.algorithm, "overlong_buffer_enable", False) and (
            lp is None or lp.mode == "dapo_soft"
        )
        if (
            lp is not None
            and lp.enabled
            and lp.mode in ("linear", "cosine")
            and not is_dapo_soft_overlong
        ):
            need_length_wrap = True
        needs_wrap = want_transcript or need_length_wrap
        if needs_wrap:
            import tempfile

            tmpdir = Path(tempfile.mkdtemp(prefix="grpo_reward_wrap_"))
            wrapper = tmpdir / "wrapped_reward.py"
            # Build wrapper code
            lp_code = ""
            if need_length_wrap:
                lp_code = f'''
from grpo_library.rewards.length import get_length_penalty, estimate_response_length
_lp_mode = "{lp.mode}"
_lp_coef = {lp.coef}
_lp_buffer = {lp.buffer_len}
_lp_max_len = {config.data.max_response_length}
'''
            wrapper_code = f"""from grpo_library.rewards.transcript import adapt_reward_fn
import importlib.util
import pathlib
_path = pathlib.Path(r"{raw_path}")
_spec = importlib.util.spec_from_file_location("_user_reward", _path)
_mod = importlib.util.module_from_spec(_spec)  # type: ignore
assert _spec and _spec.loader
_spec.loader.exec_module(_mod)  # type: ignore
_fn = getattr(_mod, "{config.reward.name}")
_adapted = adapt_reward_fn(_fn)
{lp_code}
def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    base = _adapted(data_source, solution_str, ground_truth, extra_info, **kwargs)
    score = base["score"] if isinstance(base, dict) and "score" in base else float(base) if isinstance(base, (int,float)) else 0.0
    reason = base.get("reason","") if isinstance(base, dict) else ""
    if {need_length_wrap!s}:
        resp_len = len(str(solution_str).split())
        try:
            if extra_info and isinstance(extra_info.get("prompt"), list):
                from grpo_library.rewards.length import estimate_response_length
                transcript = extra_info.get("prompt", []) + [{{"role":"assistant","content":solution_str}}]
                resp_len = estimate_response_length(transcript)
        except Exception:
            pass
        penalty = get_length_penalty(resp_len, _lp_max_len, mode=_lp_mode, coef=_lp_coef, buffer_len=_lp_buffer)
        score = float(score) + float(penalty)
        if isinstance(base, dict):
            base["score"] = score
            base["length_penalty"] = penalty
            base["response_len"] = resp_len
            return base
    if isinstance(base, dict):
        return base
    return score
"""
            wrapper.write_text(wrapper_code)
            return str(wrapper.resolve())
        return str(raw_path)

    reward_path = _resolve_reward_path()

    # Map algorithm.name to verl adv_estimator and derived defaults (Dr GRPO / DAPO)
    algo_name = config.algorithm.name
    verl_adv = "grpo"
    if algo_name in ("dr_grpo", "dapo") or algo_name == "grpo":
        verl_adv = "grpo"
    else:
        verl_adv = "grpo"
    # allow explicit adv_estimator override if user set it
    if config.algorithm.adv_estimator is not None and config.algorithm.adv_estimator != algo_name:
        verl_adv = config.algorithm.adv_estimator

    # Resolve norm flag (default True for grpo, False for dr_grpo/dapo)
    norm_flag = config.algorithm.norm_adv_by_std_in_grpo
    if norm_flag is None:
        norm_flag = algo_name not in ("dr_grpo", "dapo")

    overrides: list[str] = [
        f"algorithm.adv_estimator={verl_adv}",
        f"algorithm.norm_adv_by_std_in_grpo={norm_flag!s}",
        f"algorithm.use_kl_in_reward={config.algorithm.use_kl_in_reward!s}",
        f"data.train_files={train_file}",
        f"data.val_files=['{val_file}']",
        "data.return_raw_chat=True",
        "+data.apply_chat_template_kwargs.enable_thinking=False",
        f"data.train_batch_size={config.data.train_batch_size}",
        f"data.max_prompt_length={config.data.max_prompt_length}",
        f"data.max_response_length={config.data.max_response_length}",
        f"data.filter_overlong_prompts={config.data.filter_overlong_prompts!s}",
        f"data.truncation={config.data.truncation}",
        f"actor_rollout_ref.model.path={model_path}",
        "+actor_rollout_ref.model.override_config.attn_implementation="
        + _resolve_training_attn(config, model_path),
    ]
    if _is_moe_model(config.model.name, model_path):
        # MoE expert dispatch: eager python loop over all experts is 60-160x
        # slower than torch grouped_mm (benched on H100). Backend safety net
        # also applied in patches/transformers_compat.py.
        overrides.append(
            "+actor_rollout_ref.model.override_config._experts_implementation=grouped_mm"
        )
    if config.model.language_model_only:
        overrides.append("+actor_rollout_ref.model.override_config.language_model_only=true")
    overrides.extend(
        [
            "actor_rollout_ref.model.use_remove_padding=True",
            f"actor_rollout_ref.model.use_liger={str(config.actor.use_liger).lower()}",
            f"actor_rollout_ref.model.enable_gradient_checkpointing={str(config.actor.enable_gradient_checkpointing).lower()}",
            f"actor_rollout_ref.model.lora_rank={config.lora.rank}",
            f"actor_rollout_ref.model.lora_alpha={config.lora.alpha}",
            f"actor_rollout_ref.model.target_modules={_fmt_target_modules(_lora_targets(config))}",
            f"actor_rollout_ref.actor.optim.lr={config.actor.learning_rate}",
            f"actor_rollout_ref.actor.optim.weight_decay={config.actor.weight_decay}",
            f"actor_rollout_ref.actor.optim.lr_scheduler_type={config.actor.lr_scheduler_type}",
            f"actor_rollout_ref.actor.optim.betas={config.actor.betas}",
            f"actor_rollout_ref.actor.optim.clip_grad={config.actor.grad_clip}",
            f"actor_rollout_ref.actor.optim.min_lr_ratio={config.actor.min_lr_ratio}",
            f"actor_rollout_ref.actor.ppo_mini_batch_size={config.actor.ppo_mini_batch_size}",
            f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={_effective_micro}",
            f"actor_rollout_ref.actor.use_dynamic_bsz={config.actor.use_dynamic_bsz!s}",
            f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={config.actor.ppo_max_token_len_per_gpu}",
            f"actor_rollout_ref.actor.use_torch_compile={config.actor.use_torch_compile!s}",
            f"actor_rollout_ref.actor.entropy_from_logits_with_chunking={config.actor.entropy_from_logits_with_chunking!s}",
            f"actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size={config.actor.ulysses_sequence_parallel_size}",
            f"actor_rollout_ref.actor.clip_ratio={config.algorithm.clip_ratio}",
            f"actor_rollout_ref.actor.clip_ratio_low={config.algorithm.clip_ratio_low if config.algorithm.clip_ratio_low is not None else config.algorithm.clip_ratio}",
            f"actor_rollout_ref.actor.clip_ratio_high={config.algorithm.clip_ratio_high if config.algorithm.clip_ratio_high is not None else config.algorithm.clip_ratio}",
            f"actor_rollout_ref.actor.use_kl_loss={config.algorithm.use_kl_loss!s}",
            f"actor_rollout_ref.actor.kl_loss_coef={config.algorithm.kl_loss_coef}",
            f"actor_rollout_ref.actor.kl_loss_type={config.algorithm.kl_loss_type}",
            f"actor_rollout_ref.actor.loss_agg_mode={config.algorithm.loss_agg_mode}",
            f"actor_rollout_ref.actor.entropy_coeff={config.algorithm.entropy_coeff}",
            f"actor_rollout_ref.actor.grad_clip={config.actor.grad_clip}",
            f"actor_rollout_ref.actor.fsdp_config.param_offload={config.actor.param_offload!s}",
            f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={config.actor.optimizer_offload!s}",
            f"actor_rollout_ref.actor.strategy={config.actor.fsdp_strategy}",
            f"actor_rollout_ref.actor.fsdp_config.forward_prefetch={str(True).lower()}",
            # false -> SHARD_GRAD_OP: frozen base stays gathered between forward and
            # backward (no second all-gather). Default true until memory saver lands.
            f"actor_rollout_ref.actor.fsdp_config.reshard_after_forward={str(config.actor.reshard_after_forward).lower()}",
            f"actor_rollout_ref.ref.log_prob_use_dynamic_bsz={config.actor.use_dynamic_bsz!s}",
            f"actor_rollout_ref.rollout.log_prob_use_dynamic_bsz={config.actor.use_dynamic_bsz!s}",
            f"actor_rollout_ref.ref.fsdp_config.param_offload={config.actor.param_offload!s}",
            f"actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu={_effective_micro}",
            f"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu={_effective_micro}",
            f"actor_rollout_ref.rollout.tensor_model_parallel_size={tp_size}",
            f"actor_rollout_ref.rollout.name={rollout_engine}",
            f"actor_rollout_ref.rollout.mode={config.rollout.mode}",
            "actor_rollout_ref.rollout.free_cache_engine=True",
            f"actor_rollout_ref.rollout.gpu_memory_utilization={_gpu}",
            f"actor_rollout_ref.rollout.max_num_batched_tokens={config.rollout.max_num_batched_tokens}",
            f"actor_rollout_ref.rollout.max_num_seqs={config.rollout.max_num_seqs}",
            f"actor_rollout_ref.rollout.enable_chunked_prefill={config.rollout.enable_chunked_prefill!s}",
            f"actor_rollout_ref.rollout.enable_prefix_caching={config.rollout.enable_prefix_caching!s}",
            f"actor_rollout_ref.rollout.n={config.rollout.n}",
            f"actor_rollout_ref.rollout.temperature={config.rollout.temperature}",
            f"actor_rollout_ref.rollout.top_p={config.rollout.top_p}",
            f"actor_rollout_ref.rollout.top_k={config.rollout.top_k}",
            f"actor_rollout_ref.rollout.enforce_eager={config.rollout.enforce_eager!s}",
            f"actor_rollout_ref.rollout.load_format={config.rollout.load_format}",
            f"actor_rollout_ref.rollout.layered_summon={config.rollout.layered_summon!s}",
            f"actor_rollout_ref.rollout.multi_stage_wake_up={config.rollout.multi_stage_wake_up!s}",
            "actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes="
            + __import__("os").environ.get("GRPO_UPDATE_BUCKET_MB", "4096"),
            "actor_rollout_ref.rollout.val_kwargs.do_sample=True",
            "actor_rollout_ref.rollout.val_kwargs.n=2",
            f"reward.custom_reward_function.path={reward_path}",
            f"reward.custom_reward_function.name={(config.reward.name if config.reward is not None else 'compute_score')}",
            "trainer.critic_warmup=0",
            f"trainer.logger={_logger_config(config)}",
            "trainer.project_name=grpo-lib",
            f"trainer.experiment_name={config.run_name}",
            f"trainer.n_gpus_per_node={config.distributed.n_gpus_per_node}",
            f"trainer.nnodes={config.distributed.nnodes}",
            f"trainer.default_local_dir={config.training.output_dir}",
            f"trainer.validation_data_dir={config.training.output_dir}",
            f"trainer.val_before_train={config.training.val_before_train!s}",
            f"trainer.log_val_generations={config.training.log_val_generations}",
            f"trainer.save_freq={config.training.save_freq}",
            f"trainer.test_freq={config.training.test_freq}",
            f"trainer.total_epochs={config.training.total_epochs}",
            f"actor_rollout_ref.nccl_timeout={config.distributed.nccl_timeout}",
        ]
    )

    if config.training.max_steps is not None:
        overrides.append(f"trainer.total_training_steps={config.training.max_steps}")

    # Optimizer scheduler and warmup
    if config.actor.warmup_steps > 0:
        overrides.append(
            f"actor_rollout_ref.actor.optim.lr_warmup_steps={config.actor.warmup_steps}"
        )
        overrides.append("actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0")
    elif config.actor.warmup_ratio > 0:
        overrides.append("actor_rollout_ref.actor.optim.lr_warmup_steps=-1")
        overrides.append(
            f"actor_rollout_ref.actor.optim.lr_warmup_steps_ratio={config.actor.warmup_ratio}"
        )
    else:
        overrides.append("actor_rollout_ref.actor.optim.lr_warmup_steps=0")
        overrides.append("actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0")

    if config.actor.total_training_steps is not None:
        overrides.append(
            f"actor_rollout_ref.actor.optim.total_training_steps={config.actor.total_training_steps}"
        )
    elif config.training.max_steps is not None:
        overrides.append(
            f"actor_rollout_ref.actor.optim.total_training_steps={config.training.max_steps}"
        )

    if config.logging.wandb_enabled:
        overrides.append(f"trainer.project_name={config.logging.wandb_project}")
        if config.logging.wandb_run_name:
            overrides.append(f"trainer.experiment_name={config.logging.wandb_run_name}")
        # wandb entity/tags/mode via env are handled in run_training

    # log_interval handled via console logger interval (no direct trainer field)
    # if config.logging.log_interval is not None: pass

    if config.actor.fsdp_strategy == "fsdp2" and not is_gemma:
        overrides.append("+actor_rollout_ref.actor.fsdp_config.wrap_policy.disable=True")

    if not is_gemma:
        overrides.append("+actor_rollout_ref.model.target_parameters=null")
        overrides.append(f"+actor_rollout_ref.model.lora.merge={str(config.lora.merge).lower()}")

    if config.actor.freeze_vision_tower:
        overrides.append("actor_rollout_ref.actor.freeze_vision_tower=True")

    # lora.exclude_modules (PEFT regex / name) was accepted but never forwarded; only
    # emitted when set, so default configs produce identical overrides.
    if config.lora.exclude_modules:
        _excl = str(config.lora.exclude_modules).replace("'", "\\'")
        overrides.append(f"actor_rollout_ref.model.exclude_modules='{_excl}'")

    # Propagate attention_backend to SGLang (FA3 training handled via _resolve_training_attn; FlashInfer via rollout)
    effective_backend = _resolve_rollout_backend(config)
    overrides.append(
        f"+actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend={effective_backend}"
    )
    # Opt-in FlashInfer GDN decode for hybrid linear models (Qwen3.5 MoE).
    # Prefill stays on triton (flashinfer prefill crashes on our stack), so
    # this only swaps the decode kernel. GRPO_LINEAR_ATTN_DECODE_BACKEND=flashinfer.
    _lin_dec = os.environ.get("GRPO_LINEAR_ATTN_DECODE_BACKEND", "").lower().strip()
    if _lin_dec in ("flashinfer", "triton"):
        overrides.append(
            f"+actor_rollout_ref.rollout.engine_kwargs.sglang.linear_attn_decode_backend={_lin_dec}"
        )
    # Opt-in train-vs-rollout mismatch diagnostics: the rollout engine returns token log-probs,
    # which makes on_policy keep the old_log_prob pass and verl log
    # training/rollout_probs_diff_{mean,max,std} + rollout_actor_probs_pearson_corr.
    # Use it to validate any inference-engine change (kernels, all-reduce, quantization).
    if os.environ.get("GRPO_ROLLOUT_LOG_PROBS", "").lower().strip() in ("1", "true", "yes"):
        overrides.append("actor_rollout_ref.rollout.calculate_log_probs=True")
    # Opt-in LoRA-aware fused lm_head log-prob/entropy (never materializes [tokens, vocab]
    # logits; see patches/fused_lora_logprobs.py). The worker-side patch reads the same env.
    from grpo_library.patches import fused_lora_logprobs as _flp

    if _flp.enabled():
        overrides.append("actor_rollout_ref.model.use_fused_kernels=True")
        overrides.append(
            f"actor_rollout_ref.model.fused_kernel_options.impl_backend={_flp.backend()}"
        )
    # Opt-in NCCL allreduce for rollout (disables SGLang custom allreduce).
    # GRPO_DISABLE_CUSTOM_ALL_REDUCE=1. Custom allreduce IPC handles break
    # CUDA-graph capture above bs=1 on this image; NCCL may allow graphs.
    if os.environ.get("GRPO_DISABLE_CUSTOM_ALL_REDUCE", "").lower().strip() in ("1", "true", "yes"):
        overrides.append(
            "+actor_rollout_ref.rollout.engine_kwargs.sglang.disable_custom_all_reduce=true"
        )

    # Expert Parallel for MoE SGLang (EP) - enabled via GRPO_ENABLE_EP=1 or config.rollout.enable_expert_parallel
    _enable_ep_env = __import__("os").environ.get("GRPO_ENABLE_EP", "").lower().strip() in (
        "1",
        "true",
        "yes",
    )
    _ep_size_env = __import__("os").environ.get("GRPO_EP_SIZE", "").strip()
    _tp_size_env = __import__("os").environ.get("GRPO_TP_SIZE", "").strip()
    _use_deepep = __import__("os").environ.get("GRPO_USE_DEEPEP", "").lower().strip() in (
        "1",
        "true",
        "yes",
    )
    _ep_requested = _is_ep_requested(config.rollout)
    if _ep_requested:
        try:
            _ep_size = (
                int(_ep_size_env)
                if _ep_size_env.isdigit()
                else int(getattr(config.rollout, "expert_parallel_size", 1))
            )
            if _ep_size <= 1:
                _ep_size = int(config.rollout.tensor_parallel_size) if _enable_ep_env else _ep_size
            if _ep_size > 1:
                # Verl requires expert_parallel_size == tensor_parallel_size * data_parallel_size for non-trtllm
                # Handle TP1+EP8 hybrid via data_parallel_size = ep // tp when divisible.
                _tp_effective = int(config.rollout.tensor_parallel_size)
                if _tp_size_env.isdigit():
                    _tp_effective = int(_tp_size_env)
                # Set TP override first if requested
                if _tp_size_env.isdigit():
                    _tp_ov = int(_tp_size_env)
                    if _tp_ov >= 1:
                        overrides.append(
                            f"actor_rollout_ref.rollout.tensor_model_parallel_size={_tp_ov}"
                        )
                        _tp_effective = _tp_ov
                # If TP*DP != EP, set DP to satisfy assertion (e.g. TP1 EP8 -> DP8)
                _dp_needed = None
                if _ep_size != _tp_effective:
                    if _ep_size % _tp_effective == 0:
                        _dp_needed = _ep_size // _tp_effective
                        overrides.append(
                            f"actor_rollout_ref.rollout.data_parallel_size={_dp_needed}"
                        )
                    else:
                        # Fallback: adjust EP to TP to avoid assertion, keep SGLang ep_size for engine
                        pass
                overrides.append(f"actor_rollout_ref.rollout.expert_parallel_size={_ep_size}")
                overrides.append(
                    f"+actor_rollout_ref.rollout.engine_kwargs.sglang.ep_size={_ep_size}"
                )
                # deepep adds ~25GB (58GB vs 33GB); default a2a none, opt-in via GRPO_USE_DEEPEP=1
                _tp_for_deepep = _tp_effective
                if _use_deepep and _ep_size == _tp_for_deepep:
                    overrides.append(
                        "+actor_rollout_ref.rollout.engine_kwargs.sglang.moe_a2a_backend=deepep"
                    )
        except Exception:
            pass
    # If variant requested explicit FlashInfer but config was fa3 (training-only), ensure FlashInfer propagates
    if os.environ.get("GRPO_ATTENTION_VARIANT", "").lower().strip() in (
        "fa3+flashinfer",
        "fa3_flashinfer",
        "combined",
    ):
        if effective_backend != "flashinfer":
            # combined forces flashinfer rollout if available
            try:
                import importlib.util as _ilu

                if _ilu.find_spec("flashinfer") is not None:
                    overrides[-1] = (
                        "+actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=flashinfer"
                    )
            except Exception:
                pass

    is_moe_model = False
    if is_gemma:
        overrides.extend(_gemma_overrides(config, str(model_path)))
    else:
        # Graph caps for dense + non-gemma MoE (gemma path applies them inside
        # _gemma_overrides). Without this, sglang captures up to bs=512 and OOMs.
        overrides.extend(_rollout_graph_overrides(config))
        # Generic MoE handling for all models (including Qwen): apply MoE rank split and bf16 for sglang MoE
        spec = resolve_model(config.model.name)
        is_moe_model = False
        if (
            spec is not None
            and getattr(spec, "is_moe", False)
            or _get_active_experts(str(model_path)) is not None
        ):
            is_moe_model = True
        if is_moe_model:
            computed = _compute_moe_ranks(config, str(model_path))
            if computed is not None:
                per_rank, active = computed
                # Only set if not already set via _gemma_overrides (gemma already handled)
                if not is_gemma:
                    expert_rank = (
                        config.lora.expert_rank if config.lora.expert_rank is not None else per_rank
                    )
                    shared_rank = (
                        config.lora.shared_expert_rank
                        if config.lora.shared_expert_rank is not None
                        else per_rank
                    )
                    if config.lora.expert_rank is not None and config.lora.expert_rank != per_rank:
                        warnings.warn(
                            f"MoE expert_rank {config.lora.expert_rank} != computed {per_rank} (r={config.lora.rank} y={active})"
                        )
                    if (
                        config.lora.shared_expert_rank is not None
                        and config.lora.shared_expert_rank != per_rank
                    ):
                        warnings.warn(
                            f"MoE shared_expert_rank {config.lora.shared_expert_rank} != computed {per_rank}"
                        )
                    overrides.append(f"+actor_rollout_ref.model.lora.expert_rank={expert_rank}")
                    overrides.append(
                        f"+actor_rollout_ref.model.lora.shared_expert_rank={shared_rank}"
                    )
                    if config.rollout.engine == "sglang":
                        overrides.append(
                            f"+actor_rollout_ref.rollout.engine_kwargs.sglang.max_moe_lora_rank={expert_rank}"
                        )
                        # Enable fast sync for Qwen MoE when requested (sync_mode fast)
                        if (
                            config.lora.sync_mode == "fast"
                            or config.rollout.lora_fast_sync
                            or (
                                config.lora.sync_mode == "default" and _default_sync_is_fast(config)
                            )
                        ):
                            _check_multinode_fast_sync(config)
                            overrides.extend(
                                [
                                    "++actor_rollout_ref.model.lora.merge=false",
                                    "++actor_rollout_ref.model.lora.sync_mode=fast",
                                    "+actor_rollout_ref.rollout.engine_kwargs.sglang.enable_lora_fast_sync=true",
                                    "+actor_rollout_ref.rollout.engine_kwargs.sglang.lora_fast_sync_transport=cuda_ipc",
                                    "+actor_rollout_ref.rollout.engine_kwargs.sglang.lora_fast_sync_replacement=inplace",
                                    "+actor_rollout_ref.rollout.engine_kwargs.sglang.lora_fast_sync_checksum=metadata",
                                    *_lora_serving_overrides(True),
                                ]
                            )
                            __import__("os").environ.setdefault(
                                "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "1"
                            )
                        else:
                            overrides.extend(_lora_serving_overrides(False))
                        overrides.extend(_bf16_fsdp_overrides())

    if not is_gemma and not is_moe_model:
        # Dense path: same FSDP1 + use_orig_params + bf16 the is_moe_model
        # branch appends for MoE above (gemma via _gemma_overrides). Without
        # bf16, the base loads fp32 while adapters are cast to bf16 and FSDP
        # flatten fails on mixed dtypes; without use_orig_params it fails on
        # mixed requires_grad (frozen base vs trainable adapters).
        # FSDP2 is opt-in: actor.fsdp_strategy=fsdp2 AND GRPO_ENABLE_FSDP2=1. Without the
        # env the strategy stays forced to FSDP1 exactly as before (use_orig_params and
        # the bf16 overrides are FSDP1-only knobs / shared dtypes, harmless under FSDP2).
        dense_strategy = "fsdp"
        if config.actor.fsdp_strategy == "fsdp2":
            if os.environ.get("GRPO_ENABLE_FSDP2", "").lower().strip() in ("1", "true", "yes"):
                dense_strategy = "fsdp2"
            else:
                warnings.warn(
                    "actor.fsdp_strategy=fsdp2 is overridden to FSDP1 for dense models (and "
                    "wrap_policy.disable=True then makes the whole model one FSDP1 unit); "
                    "set GRPO_ENABLE_FSDP2=1 to actually run FSDP2."
                )
        overrides.extend(
            [
                f"actor_rollout_ref.actor.strategy={dense_strategy}",
                "actor_rollout_ref.actor.fsdp_config.use_orig_params=true",
                "actor_rollout_ref.ref.fsdp_config.use_orig_params=true",
            ]
        )
        overrides.extend(_bf16_fsdp_overrides())

    # Dr GRPO constant length normalization: loss_scale_factor = max_response_length
    if config.algorithm.loss_scale_factor is not None:
        overrides.append(
            f"actor_rollout_ref.actor.loss_scale_factor={config.algorithm.loss_scale_factor}"
        )
    elif algo_name == "dr_grpo":
        overrides.append(
            f"actor_rollout_ref.actor.loss_scale_factor={config.data.max_response_length}"
        )

    # Overlong buffer (DAPO soft penalty) via verl reward manager
    if config.algorithm.overlong_buffer_enable:
        buf_len = config.algorithm.overlong_buffer_len or config.algorithm.length_penalty.buffer_len
        penalty = (
            config.algorithm.overlong_penalty_factor
            if config.algorithm.overlong_penalty_factor
            else config.algorithm.length_penalty.coef
        )
        overrides.append("+reward.reward_kwargs.overlong_buffer_cfg.enable=True")
        overrides.append(f"+reward.reward_kwargs.overlong_buffer_cfg.len={buf_len}")
        overrides.append(f"+reward.reward_kwargs.overlong_buffer_cfg.penalty_factor={penalty}")
        overrides.append("+reward.reward_kwargs.overlong_buffer_cfg.log=True")
        overrides.append(f"+reward.reward_kwargs.max_resp_len={config.data.max_response_length}")
    elif (
        config.algorithm.length_penalty.enabled
        and config.algorithm.length_penalty.mode == "dapo_soft"
    ):
        # User enabled dapo_soft via length_penalty but overlong not flagged - still enable
        buf_len = config.algorithm.length_penalty.buffer_len
        overrides.append("+reward.reward_kwargs.overlong_buffer_cfg.enable=True")
        overrides.append(f"+reward.reward_kwargs.overlong_buffer_cfg.len={buf_len}")
        overrides.append(
            f"+reward.reward_kwargs.overlong_buffer_cfg.penalty_factor={config.algorithm.length_penalty.coef}"
        )
        overrides.append(f"+reward.reward_kwargs.max_resp_len={config.data.max_response_length}")

    # Filter groups (DAPO dynamic sampling) - filter zero-advantage groups
    if config.algorithm.filter_groups.enabled:
        metric = config.algorithm.filter_groups.metric or "score"
        overrides.append("algorithm.filter_groups.enable=True")
        overrides.append(f"algorithm.filter_groups.metric={metric}")
        overrides.append(
            f"algorithm.filter_groups.max_num_gen_batches={config.algorithm.filter_groups.max_num_gen_batches}"
        )
        # Also enable verl's dynamic batching if filtering
        overrides.append(f"+data.gen_batch_size={config.data.train_batch_size * 2}")

    overrides.extend(
        [
            "actor_rollout_ref.model.trust_remote_code=True",
            "data.trust_remote_code=True",
        ]
    )
    # Perf optimizations when GRPO_PERF env set or perf config detected
    perf_mode = __import__("os").environ.get("GRPO_PERF", "") not in ("", "0", "false", "no")
    if perf_mode:
        # Larger batched tokens for higher throughput (only when explicitly perf)
        overrides.append("actor_rollout_ref.rollout.max_num_batched_tokens=16384")
        overrides.append("actor_rollout_ref.rollout.max_num_seqs=1024")
        overrides.append("actor_rollout_ref.rollout.max_model_len=4096")
        # Disable val generation for speed when test_freq -1 already
        # Increase micro batch for better GPU utilization
        # (already via config ppo_micro_batch_size_per_gpu)

    # (No async checkpoint override: verl only implements async_save for Megatron,
    # and trainer.checkpoint.async_save is not read at all. Checkpoint cost is
    # handled by patches/lora_ckpt.py saving adapter tensors only.)

    # Opt-in: skip verl's runtime overlong-prompt filter (~50 s on 8-row smokes). prepare-data does
    # NOT filter by length and the async agent loop does not truncate, so with real data an overlong
    # prompt crashes rollout ("Sizes of tensors must match"); only skip it for pre-filtered smoke data.
    if os.environ.get("GRPO_SKIP_REFILTER", "0").lower().strip() in ("1", "true", "yes"):
        overrides.append("data.filter_overlong_prompts=False")

    ray_num_cpus = os.environ.get("RAY_NUM_CPUS", "32")
    overrides.append(f"ray_kwargs.ray_init.num_cpus={ray_num_cpus}")

    return overrides


def _cleanup_shm() -> None:
    import shutil

    for p in ("/dev/shm/verl-cache", "/dev/shm/verl_cache"):
        try:
            if Path(p).exists():
                shutil.rmtree(p, ignore_errors=True)
        except Exception:
            pass


def _apply_rollout_env_defaults(config: ExperimentConfig) -> None:
    """Runtime env defaults read by rollout workers (GRPO_* reaches Ray workers via main_grpo).

    GRPO_SGLANG_MEMORY_SAVER defaults to 1: SGLang frees its KV cache during the actor
    update. With it off, SGLang keeps its whole gpu_memory_utilization slice resident
    through training, so the slice has to stay small and long generations queue for KV.
    Measured (SGLang on GPU0, rollout -> update; warm step):
      Qwen3.8-27B dense TP4 LoRA, multi-turn: 40.6 -> 20.8 GiB; with util 0.55 the KV pool
        went 101k -> 653k tokens/engine and generation 540 s -> 215 s/step.
      Qwen3.5-35B EP8: off 28.2 -> 27.3 GiB, on 28.2 -> 18.1 GiB; step 69.7 vs 68.4 s.
      Gemma4-26B EP8: off 25.2 -> 24.0, on 25.9 -> 18.2 GiB; step 51.4 vs 52.5 s. Needs the
        SWAKVPool fix (docker/sglang-swa-memory-saver.patch); without it
        Gemma released nothing (26.5 -> 23.0 GiB) and was excluded from this default.
    Opt out with GRPO_SGLANG_MEMORY_SAVER=0.

    GRPO_FUSED_LORA_LOGPROBS defaults to 1 for dense Qwen3 only (the validated case): the actor
    never materializes [tokens, vocab] logits. Qwen3-8B, 2026-10-01: 3+3 40-step GRPO runs on
    one node showed no effect on KL / entropy / score (permutation p 0.5-1.0), log-probs closer
    to fp32 (3.7e-6 vs 6.0e-3) and peak alloc 19 vs 28 GB. MoE, VL and softcapped (Gemma)
    models keep it off. An explicit GRPO_FUSED_LORA_LOGPROBS=0/1 wins.
    """
    os.environ.setdefault("GRPO_SGLANG_MEMORY_SAVER", "1")
    if "GRPO_FUSED_LORA_LOGPROBS" not in os.environ and _fused_logprobs_default_ok(config):
        os.environ["GRPO_FUSED_LORA_LOGPROBS"] = "1"


def _fused_logprobs_default_ok(config: ExperimentConfig) -> bool:
    """True for dense Qwen3 (model_type qwen3, no vision / softcapping / experts)."""
    try:
        model_path = config.model.path or resolve_model_path(
            config.model.name, config.model.cache_dir
        )
    except Exception:
        return False
    if _is_moe_model(config.model.name, str(model_path)):
        return False
    try:
        data = json.loads((Path(model_path) / "config.json").read_text())
    except Exception:
        return False
    text = data.get("text_config") or data
    # Tied models train no LM-head adapter (see _lora_targets), which is what the kernel is for.
    if text.get("tie_word_embeddings"):
        return False
    if data.get("model_type") != "qwen3" or "vision_config" in data:
        return False
    if (
        text.get("final_logit_softcapping")
        or text.get("num_experts")
        or text.get("num_local_experts")
    ):
        return False
    return True


def _set_file_logger_path(output_dir: Path) -> None:
    """Point verl's file logger at <output_dir>/metrics.jsonl for THIS run.

    A user-set VERL_FILE_LOGGER_PATH wins. Otherwise the path is (re)set every call, so a
    second in-process run_training does not write into the first run's file. verl opens the
    file with "wb", so an existing metrics.jsonl (e.g. before a resume) is rotated to
    metrics.<n>.jsonl instead of being truncated.
    """
    if os.environ.get("VERL_FILE_LOGGER_PATH") and not os.environ.get("_GRPO_FILE_LOGGER_AUTO"):
        return
    path = output_dir / "metrics.jsonl"
    if path.is_file() and path.stat().st_size > 0:
        n = 1
        while (output_dir / f"metrics.{n}.jsonl").exists():
            n += 1
        path.rename(output_dir / f"metrics.{n}.jsonl")
    os.environ["VERL_FILE_LOGGER_PATH"] = str(path)
    os.environ["_GRPO_FILE_LOGGER_AUTO"] = "1"


def _warn_unsupported_overrides(overrides: list[str]) -> None:
    """Warn about verl settings that silently do nothing or bypass grpo-lib's patches."""

    for o in overrides:
        key, _, val = o.lstrip("+").partition("=")
        if key.endswith("rollout.over_sample_rate") and val.strip() not in ("0", "0.0"):
            warnings.warn(
                "rollout.over_sample_rate is declared but never read by this verl version; it has no effect"
            )
        if key.endswith("use_legacy_worker_impl") and val.strip().lower() in ("disable", "false"):
            warnings.warn(
                "use_legacy_worker_impl=disable selects verl's new engine workers; grpo-lib's worker patches "
                "(lora_ckpt strict load, dynamic_bsz_sync, fsdp/LoRA sync patches) target the legacy fsdp_workers "
                "and do not apply"
            )


def run_training(config: ExperimentConfig, extra_overrides: list[str] | None = None) -> int:
    _apply_rollout_env_defaults(config)
    _validate_gemma_config(config)
    _cleanup_shm()
    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dump_resolved_config(config, output_dir)
    _set_file_logger_path(output_dir)

    if config.logging.wandb_enabled:
        if config.logging.wandb_api_key:
            os.environ["WANDB_API_KEY"] = config.logging.wandb_api_key
        if config.logging.wandb_entity:
            os.environ["WANDB_ENTITY"] = config.logging.wandb_entity
        if config.logging.wandb_run_name:
            os.environ["WANDB_NAME"] = config.logging.wandb_run_name
        else:
            os.environ.setdefault("WANDB_NAME", config.run_name)
        if config.logging.wandb_project:
            os.environ.setdefault("WANDB_PROJECT", config.logging.wandb_project)
        if config.logging.wandb_tags:
            os.environ["WANDB_TAGS"] = ",".join(config.logging.wandb_tags)
        os.environ["WANDB_MODE"] = config.logging.wandb_mode
        if config.logging.wandb_mode == "disabled":
            os.environ["WANDB_DISABLED"] = "true"
    else:
        # Ensure wandb not accidentally triggered
        if os.environ.get("WANDB_MODE") == "disabled":
            pass
        elif "WANDB_API_KEY" not in os.environ and config.logging.wandb_mode != "online":
            os.environ.setdefault("WANDB_MODE", "disabled")
            os.environ.setdefault("WANDB_DISABLED", "true")

    if config.lora.modules_to_save:
        os.environ["GRPO_LORA_MODULES_TO_SAVE"] = ",".join(config.lora.modules_to_save)
    os.environ["GRPO_APPLY_PATCHES"] = "1"

    apply_all_patches(config.lora.modules_to_save)
    try:
        install_sitecustomize()
    except Exception:
        pass

    overrides = build_verl_overrides(config)
    if extra_overrides:
        overrides.extend(extra_overrides)
    _warn_unsupported_overrides(overrides)

    cmd = [sys.executable, "-m", "grpo_library.main_grpo", *overrides]
    print("Launching:", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def run_smoke(config_path: str | Path) -> int:
    from grpo_library.config import load_config

    config = load_config(config_path)
    return run_training(config)
