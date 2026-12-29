"""Gemma 4 LoRA fast sync bridge for colocated SGLang.

EP+FSDP extension: delta-only (get_peft_state_dict 24-192MiB), per-EP IPC,
FSDP dense vs EP experts hybrid, TP backward-compat.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

import torch

logger = logging.getLogger(__name__)


@dataclass
class Gemma4FastSyncState:
    flat: torch.Tensor
    request: dict[str, Any]
    buckets: list[torch.Tensor]
    version: int = 0


_SERVER_LORA_VERSION_ATTR = "_grpo_gemma4_server_lora_version"
_ALREADY_AT_VERSION_RE = re.compile(r"already at version ['\"]?([^'\"]+)['\"]?", re.IGNORECASE)
_STALE_VERSION_RE = re.compile(r"active version is ['\"]?([^'\"]+)['\"]?", re.IGNORECASE)


def _fast_sync_start_version() -> int:
    raw = os.environ.get("GRPO_FAST_SYNC_START_VERSION", "100").strip()
    try:
        start = int(raw)
    except ValueError:
        start = 100
    return max(1, start)


def _get_server_lora_version(server_adapter: Any) -> int | None:
    value = getattr(server_adapter, _SERVER_LORA_VERSION_ATTR, None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _set_server_lora_version(server_adapter: Any, version: int | None) -> None:
    setattr(server_adapter, _SERVER_LORA_VERSION_ATTR, version)


def _parse_active_version_from_error(message: str) -> int | None:
    for pattern in (_ALREADY_AT_VERSION_RE, _STALE_VERSION_RE):
        match = pattern.search(message)
        if match is None:
            continue
        token = match.group(1).strip().strip("'\"").rstrip(".")
        if token.isdecimal():
            return int(token)
    return None


def _resolve_next_fast_sync_version(
    server_adapter: Any,
    state: Gemma4FastSyncState | None,
    global_steps: int | None,
) -> int:
    """Return a strictly increasing LoRA version for SGLang inplace fast sync."""
    tracked = _get_server_lora_version(server_adapter)
    start = _fast_sync_start_version()
    if tracked is not None:
        next_version = tracked + 1
    elif state is not None and state.version > 0:
        next_version = state.version + 1
    else:
        next_version = start

    if global_steps is not None:
        try:
            next_version = max(next_version, int(global_steps))
        except (TypeError, ValueError):
            pass

    if state is not None and state.version > 0:
        next_version = max(next_version, state.version + 1)

    return next_version


def _json_compatible(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_compatible(item) for item in value]
    return value


def peft_config_to_dict(peft_config: Any) -> dict[str, Any]:
    if hasattr(peft_config, "to_dict"):
        config = peft_config.to_dict()
    else:
        config = asdict(peft_config)
    return _json_compatible(config)


# Last fast-sync update breakdown (seconds unless *_ms); read by patches/uw_profile.py.
LAST_FAST_SYNC_PROFILE: dict[str, Any] = {}


def _profile_enabled() -> bool:
    return os.environ.get("GRPO_PROFILE_UPDATE_WEIGHTS", "0").lower().strip() in (
        "1",
        "true",
        "yes",
    )


def _cuda_sync() -> None:
    if _profile_enabled() and torch.cuda.is_available():
        torch.cuda.synchronize()


def _ipc_shareable_copies(
    tensors: Iterable[tuple[str, torch.Tensor]],
) -> list[tuple[str, torch.Tensor]]:
    """CUDA tensors copied into non-expandable segments (one flat buffer).

    Used for the slow-path calls made in fast mode (first registration, fallback,
    parity check): verl's slow path gets CPU tensors and copies them to the GPU
    after ``set_expandable_segments(False)``, so its CUDA-IPC payload never lives in
    expandable segments. Fast mode collects with ``preserve_tensor_device=True``
    (GPU tensors allocated while expandable segments are on; stock or a
    fallback path), and sharing those needs ``pidfd_getfd`` (docker SYS_PTRACE).
    """
    from grpo_library.patches.lora_fast_collect import non_expandable_segments

    items = list(tensors)
    cuda = [(i, t) for i, (_, t) in enumerate(items) if isinstance(t, torch.Tensor) and t.is_cuda]
    if not cuda:
        return items
    out = list(items)
    by_dev: dict = {}
    for i, t in cuda:
        by_dev.setdefault((t.device, t.dtype), []).append((i, t))
    for (dev, dtype), group in by_dev.items():
        total = sum(t.numel() for _, t in group)
        # verl's rollout_mode already disabled expandable segments before update_weights.
        with non_expandable_segments(restore=None):
            flat = torch.empty(max(total, 1), dtype=dtype, device=dev)
        off = 0
        for i, t in group:
            n = t.numel()
            view = flat.narrow(0, off, n).view(t.shape)
            view.copy_(t)
            out[i] = (items[i][0], view)
            off += n
    return out


def _slow_path_config_dict(server_adapter: Any, peft_config: Any) -> dict[str, Any]:
    """The adapter config exactly as the slow path sends it (``wrap_lora_params``)."""
    cache = getattr(server_adapter, "_grpo_fast_sync_config_dict", None)
    if cache is not None and cache[0] is peft_config:
        return cache[1]
    try:
        config_dict = server_adapter.wrap_lora_params(peft_config, iter(()))[0]
    except Exception as exc:  # pragma: no cover - verl API drift
        logger.warning("fast sync: wrap_lora_params config failed (%s); using peft to_dict", exc)
        config_dict = peft_config_to_dict(peft_config)
    server_adapter._grpo_fast_sync_config_dict = (peft_config, config_dict)
    return config_dict


def _parity_steps() -> set[int]:
    """GRPO_FAST_SYNC_PARITY_STEPS=3,5: after the fast update of these LoRA sync calls
    (1-based count of fast-mode update_weights calls; call 1 is the slow registration;
    verl's rollout_mode passes no global_steps), also reload the same adapter through the
    slow path (debug; pair with the patched SGLang's SGLANG_LORA_BUFFER_DUMP_DIR to compare
    the resulting LoRA buffers)."""
    raw = os.environ.get("GRPO_FAST_SYNC_PARITY_STEPS", "").strip()
    return {int(x) for x in raw.replace(" ", "").split(",") if x.strip().isdigit()}


def is_gemma4_model(model_config: Any) -> bool:
    hf_config = getattr(model_config, "hf_config", None)
    model_type = str(getattr(hf_config, "model_type", "")).lower()
    architectures = getattr(hf_config, "architectures", None) or []
    return model_type == "gemma4" or any(
        "gemma4" in str(architecture).lower() for architecture in architectures
    )


def get_sync_mode(model_config: Any) -> str:
    lora_config = getattr(model_config, "lora", {}) or {}
    mode = str(lora_config.get("sync_mode", "default")).lower()
    if mode not in {"default", "slow", "fast"}:
        raise ValueError(
            f"model.lora.sync_mode must be one of default, slow, or fast; got {mode!r}."
        )
    return mode


def _to_full_tensor(t: torch.Tensor) -> torch.Tensor:
    try:
        if hasattr(t, "full_tensor"):
            return t.full_tensor()  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        if hasattr(t, "_local_tensor"):
            lt = t._local_tensor
            if isinstance(lt, torch.Tensor):
                return lt
    except Exception:
        pass
    # DTensor in torch >=2.0 may be wrapped; try to_local
    try:
        if hasattr(torch, "distributed") and hasattr(t, "to_local"):
            return t.to_local()  # type: ignore[attr-defined]
    except Exception:
        pass
    return t


def _is_expert_lora(name: str) -> bool:
    n = name.lower()
    return "experts" in n or ".moe" in n or "expert" in n


_EXPERT_RE = re.compile(r"\.experts\.(\d+)\.")


def _expert_id_from_name(name: str) -> int | None:
    m = _EXPERT_RE.search(name)
    if m is not None:
        try:
            return int(m.group(1))
        except Exception:
            return None
    # fallback: try moe.experts.0 or similar
    try:
        if "experts" in name.lower():
            # greedy extract first digit after experts
            import re as _re

            m2 = _re.search(r"experts[._-]?(\d+)", name.lower())
            if m2:
                return int(m2.group(1))
    except Exception:
        pass
    return None


def _get_ep_size(server_adapter: Any) -> int:
    # env takes precedence (set by launcher GRPO_ENABLE_EP / GRPO_EP_SIZE)
    try:
        env = os.environ.get("GRPO_EP_SIZE", "").strip()
        if env.isdigit() and int(env) > 1:
            return int(env)
        if os.environ.get("GRPO_ENABLE_EP", "").lower().strip() in ("1", "true", "yes"):
            # if enabled without explicit size, try rollout config
            pass
    except Exception:
        pass
    # try server_adapter rollout config
    for attr in ("expert_parallel_size", "ep_size", "expert_parallel"):
        try:
            v = getattr(server_adapter.config, attr, None)
            if v is not None and int(v) > 1:
                return int(v)
        except Exception:
            pass
        try:
            if isinstance(server_adapter.config, dict):
                v = server_adapter.config.get(attr)
                if v is not None and int(v) > 1:
                    return int(v)
        except Exception:
            pass
    # try engine_kwargs
    try:
        ek = getattr(server_adapter.config, "engine_kwargs", None) or getattr(
            server_adapter, "engine_kwargs", None
        )
        if isinstance(ek, dict):
            sgl = ek.get("sglang") if isinstance(ek.get("sglang"), dict) else {}
            for k in ("ep_size", "expert_parallel_size"):
                if k in ek and int(ek[k]) > 1:
                    return int(ek[k])
                if k in sgl and int(sgl[k]) > 1:
                    return int(sgl[k])
    except Exception:
        pass
    # fallback to env enable with TP size
    try:
        if os.environ.get("GRPO_ENABLE_EP", "").lower().strip() in ("1", "true", "yes"):
            tp = int(getattr(server_adapter.config, "tensor_model_parallel_size", 1) or 1)
            if tp > 1:
                return tp
    except Exception:
        pass
    return 1


def _get_tp_size(server_adapter: Any) -> int:
    try:
        return int(getattr(server_adapter.config, "tensor_model_parallel_size", 1) or 1)
    except Exception:
        return 1


def _pad_lora_rank(weight: torch.Tensor, target_rank: int, is_lora_a: bool) -> torch.Tensor:
    rank_dim = weight.dim() - (2 if is_lora_a else 1)
    rank = weight.shape[rank_dim]
    if rank == target_rank:
        return weight
    if rank > target_rank:
        raise ValueError(f"Cannot pad LoRA rank {rank} to {target_rank}.")
    padding_shape = list(weight.shape)
    padding_shape[rank_dim] = target_rank - rank
    padding = weight.new_zeros(padding_shape)
    return torch.cat((weight, padding), dim=rank_dim)


def _normalize_qkv_proj(weights: dict[str, torch.Tensor]) -> None:
    weight_names = list(weights.keys())
    target_module = {
        token
        for weight_name in weight_names
        for token in ("k_proj", "q_proj", "v_proj", "qkv_proj")
        if token in weight_name
    }
    if not target_module:
        return

    for weight_name in weight_names:
        if "q_proj" not in weight_name:
            continue
        q_name = weight_name
        k_name = weight_name.replace("q_proj", "k_proj")
        v_name = weight_name.replace("q_proj", "v_proj")
        qkv_name = weight_name.replace("q_proj", "qkv_proj")
        q_proj_weight = weights[q_name]
        k_proj_weight = weights.get(k_name)
        v_proj_weight = weights.get(v_name)
        present_weights = [
            weight for weight in (q_proj_weight, k_proj_weight, v_proj_weight) if weight is not None
        ]
        is_lora_a = "lora_A" in weight_name
        rank_dim = present_weights[0].dim() - (2 if is_lora_a else 1)
        packed_rank = max(weight.shape[rank_dim] for weight in present_weights)
        q_proj_weight = _pad_lora_rank(q_proj_weight, packed_rank, is_lora_a)
        if k_proj_weight is not None:
            k_proj_weight = _pad_lora_rank(k_proj_weight, packed_rank, is_lora_a)
        if v_proj_weight is not None:
            v_proj_weight = _pad_lora_rank(v_proj_weight, packed_rank, is_lora_a)
        if k_proj_weight is None and v_proj_weight is None:
            k_proj_weight = torch.zeros_like(q_proj_weight)
            v_proj_weight = torch.zeros_like(q_proj_weight)
        elif k_proj_weight is None:
            k_proj_weight = torch.zeros_like(v_proj_weight)
        elif v_proj_weight is None:
            v_proj_weight = torch.zeros_like(k_proj_weight)
        weights[qkv_name] = torch.cat(
            (q_proj_weight, k_proj_weight, v_proj_weight),
            0,
        )
        weights.pop(q_name)
        if k_name in weights:
            weights.pop(k_name)
        if v_name in weights:
            weights.pop(v_name)


def _lora_concat_dim(*tensors: torch.Tensor) -> int:
    """Pick the axis along which LoRA shards should be stacked.

    PEFT uses ``lora_A: (rank, in)`` and ``lora_B: (out, rank)`` so merges
    stack on dim 0. Some callers/tests use the transposed layout; in both
    cases the stack axis is the one whose extent differs across tensors.
    """
    if not tensors:
        return 0
    reference = tensors[0]
    for dim in range(reference.dim()):
        sizes = {tensor.shape[dim] for tensor in tensors}
        if len(sizes) > 1:
            return dim
    return 0


def _normalize_in_proj_qkvz(weights: dict[str, torch.Tensor]) -> None:
    """Normalize GDN in_proj tensors to SGLang's fused in_proj_qkvz layout."""
    for weight_name in list(weights.keys()):
        if "in_proj_q." in weight_name:
            k_name = weight_name.replace("in_proj_q", "in_proj_k")
            v_name = weight_name.replace("in_proj_q", "in_proj_v")
            z_name = weight_name.replace("in_proj_q", "in_proj_z")
            if k_name not in weights or v_name not in weights or z_name not in weights:
                continue
            qkvz_name = weight_name.replace("in_proj_q", "in_proj_qkvz")
            shards = (
                weights[weight_name],
                weights[k_name],
                weights[v_name],
                weights[z_name],
            )
            cat_dim = _lora_concat_dim(*shards)
            weights[qkvz_name] = torch.cat(shards, cat_dim)
            for name in (weight_name, k_name, v_name, z_name):
                weights.pop(name, None)
        elif "in_proj_qkv." in weight_name and "in_proj_qkvz" not in weight_name:
            z_name = weight_name.replace("in_proj_qkv", "in_proj_z")
            if z_name not in weights:
                continue
            qkvz_name = weight_name.replace("in_proj_qkv", "in_proj_qkvz")
            qkv = weights[weight_name]
            # One A block per q/k/v/z slice of the stacked buffer; in_proj_qkv's A is shared by q/k/v.
            shards = (
                (qkv, qkv, qkv, weights[z_name])
                if "lora_A" in weight_name
                else (qkv, weights[z_name])
            )
            cat_dim = _lora_concat_dim(*shards)
            weights[qkvz_name] = torch.cat(shards, cat_dim)
            weights.pop(weight_name)
            weights.pop(z_name)
        elif "in_proj_qkvz" in weight_name and "lora_A" in weight_name:
            ndim = weights[weight_name].dim()
            repeat_dims = [1] * ndim
            repeat_dims[ndim - 2] = 4
            weights[weight_name] = weights[weight_name].repeat(*repeat_dims)


def _normalize_in_proj_ba(weights: dict[str, torch.Tensor]) -> None:
    """Stack in_proj_b + in_proj_a → in_proj_ba for Qwen3.5 GDN layers."""
    for weight_name in list(weights.keys()):
        if "in_proj_b." in weight_name:
            a_name = weight_name.replace("in_proj_b", "in_proj_a")
            if a_name not in weights:
                continue
            ba_name = weight_name.replace("in_proj_b", "in_proj_ba")
            shards = (weights[weight_name], weights[a_name])
            cat_dim = _lora_concat_dim(*shards)
            weights[ba_name] = torch.cat(shards, cat_dim)
            weights.pop(weight_name)
            weights.pop(a_name)
        elif "in_proj_ba" in weight_name and "lora_A" in weight_name:
            ndim = weights[weight_name].dim()
            repeat_dims = [1] * ndim
            repeat_dims[ndim - 2] = 2
            weights[weight_name] = weights[weight_name].repeat(*repeat_dims)


def _drop_gdn_split_leftovers(weights: dict[str, torch.Tensor]) -> None:
    """Remove unmerged GDN split shards after fused normalization."""
    for weight_name in list(weights.keys()):
        if any(
            token in weight_name
            for token in (
                "in_proj_q.",
                "in_proj_k.",
                "in_proj_v.",
                "in_proj_z.",
                "in_proj_qkv.",
                "in_proj_b.",
                "in_proj_a.",
            )
        ):
            weights.pop(weight_name, None)


_QWEN35_FAST_SYNC_TARGETS = frozenset(
    {
        "qkv_proj",
        "o_proj",
        "out_proj",
        "in_proj_qkvz",
        "in_proj_ba",
        "gate",
        "shared_expert_gate",
        "gate_up_proj",
        "down_proj",
        "gate_up_proj_moe",
        "down_proj_moe",
        "lm_head",
        "embed_tokens",
    }
)


def _qwen_tensor_matches_fast_sync_target(name: str) -> bool:
    """Mirror SGLang get_target_module_name for Qwen3.5 fast-sync validation."""
    best: str | None = None
    for target in _QWEN35_FAST_SYNC_TARGETS:
        if target in name and (best is None or len(target) > len(best)):
            best = target
    return best is not None


_PACKED_EXPERT_RE = re.compile(r"^(.*\.experts)(?:\.base_layer)*\.lora_([AB])\.weight$")


def _canonicalize_qwen_packed_expert_weights(
    weights: dict[str, torch.Tensor],
    hf_config: Any = None,
) -> None:
    """Convert PEFT packed expert factors to SGLang's 3D expert layout."""
    hf_ns = _hf_config_namespace(hf_config)
    num_experts = int(hf_ns.num_experts)
    hidden_size = int(hf_ns.hidden_size)
    moe_intermediate_size = int(hf_ns.moe_intermediate_size)
    if num_experts <= 0:
        return

    for weight_name in list(weights.keys()):
        match = _PACKED_EXPERT_RE.match(weight_name)
        if match is None:
            continue
        weight = weights.pop(weight_name)
        if weight.dim() != 2:
            weights[weight_name] = weight
            continue

        factor = match.group(2)
        prefix = match.group(1)
        if factor == "A":
            if weight.shape[-1] == hidden_size:
                target = "gate_up_proj"
            elif weight.shape[-1] == moe_intermediate_size:
                target = "down_proj"
            else:
                weights[weight_name] = weight
                continue
            if weight.shape[0] % num_experts:
                raise ValueError(
                    f"Packed expert LoRA A rows {weight.shape[0]} are not divisible "
                    f"by num_experts={num_experts} for {weight_name}."
                )
            rank = weight.shape[0] // num_experts
            weight = weight.reshape(num_experts, rank, weight.shape[-1])
        else:
            if weight.shape[0] == 2 * moe_intermediate_size:
                target = "gate_up_proj"
            elif weight.shape[0] == hidden_size:
                target = "down_proj"
            else:
                weights[weight_name] = weight
                continue
            if weight.shape[1] % num_experts:
                raise ValueError(
                    f"Packed expert LoRA B columns {weight.shape[1]} are not "
                    f"divisible by num_experts={num_experts} for {weight_name}."
                )
            rank = weight.shape[1] // num_experts
            # PEFT ParamWrapper packs B columns rank-major: (out, r, E).
            weight = (
                weight.reshape(weight.shape[0], rank, num_experts).permute(2, 0, 1).contiguous()
            )

        canonical_name = f"{prefix}.{target}.lora_{factor}.weight"
        weights[canonical_name] = weight


def _qwen_local_serving_adapter_view(
    tensors: Iterable[tuple[str, torch.Tensor]],
    *,
    hf_config: Any = None,
) -> list[tuple[str, torch.Tensor]]:
    weights = {name: tensor for name, tensor in tensors}
    _canonicalize_qwen_packed_expert_weights(weights, hf_config)
    _normalize_qkv_proj(weights)
    _normalize_in_proj_qkvz(weights)
    _normalize_in_proj_ba(weights)
    _drop_gdn_split_leftovers(weights)
    _normalize_gate_up_proj(weights)
    return sorted(weights.items(), key=lambda item: item[0])


def _normalize_gate_up_proj(weights: dict[str, torch.Tensor]) -> None:
    for weight_name in list(weights.keys()):
        if "gate_proj" not in weight_name:
            continue
        if weights[weight_name].dim() > 2:
            continue
        up_name = weight_name.replace("gate_proj", "up_proj")
        gate_up_name = weight_name.replace("gate_proj", "gate_up_proj")
        if up_name not in weights or weights[up_name].numel() == 0:
            if ".experts." in weight_name:
                gate_up_name = weight_name.replace("gate_proj", "gate_up_proj_moe")
            weights[gate_up_name] = weights.pop(weight_name)
            if up_name in weights:
                weights.pop(up_name)
            continue
        is_lora_a = "lora_A" in weight_name
        rank_dim = weights[weight_name].dim() - (2 if is_lora_a else 1)
        packed_rank = max(
            weights[weight_name].shape[rank_dim],
            weights[up_name].shape[rank_dim],
        )
        gate_weight = _pad_lora_rank(weights[weight_name], packed_rank, is_lora_a)
        up_weight = _pad_lora_rank(weights[up_name], packed_rank, is_lora_a)
        if ".experts." in weight_name:
            gate_up_name = weight_name.replace("gate_proj", "gate_up_proj_moe")
        weights[gate_up_name] = torch.cat((gate_weight, up_weight), 0)
        weights.pop(weight_name)
        weights.pop(up_name)


def _hf_config_namespace(hf_config: Any) -> Any:
    from types import SimpleNamespace

    if hf_config is None:
        return SimpleNamespace(
            num_hidden_layers=40,
            attention_k_eq_v=False,
            num_experts=256,
            num_local_experts=256,
            hidden_size=2048,
            moe_intermediate_size=512,
        )
    text = getattr(hf_config, "text_config", hf_config)
    return SimpleNamespace(
        num_hidden_layers=int(getattr(text, "num_hidden_layers", 40) or 40),
        attention_k_eq_v=bool(getattr(text, "attention_k_eq_v", False)),
        num_experts=int(
            getattr(text, "num_experts", 256) or getattr(text, "num_local_experts", 256) or 256
        ),
        num_local_experts=int(
            getattr(text, "num_local_experts", None) or getattr(text, "num_experts", 256) or 256
        ),
        hidden_size=int(getattr(text, "hidden_size", 2048) or 2048),
        moe_intermediate_size=int(getattr(text, "moe_intermediate_size", 512) or 512),
    )


def _qwen_serving_adapter_view_sglang(
    tensors: Iterable[tuple[str, torch.Tensor]],
    *,
    peft_config: Any = None,
    hf_config: Any = None,
) -> list[tuple[str, torch.Tensor]]:
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.lora.lora import LoRAAdapter, LoRALayer
    from sglang.srt.lora.lora_config import LoRAConfig

    tensor_dict = {name: tensor for name, tensor in tensors}
    hf_ns = _hf_config_namespace(hf_config)
    if peft_config is not None:
        config_dict = peft_config_to_dict(peft_config)
    else:
        config_dict = {
            "peft_type": "LORA",
            "r": 32,
            "lora_alpha": 64,
            "target_modules": ["all"],
        }
    config = LoRAConfig(config_dict=config_dict)

    adapter = LoRAAdapter.__new__(LoRAAdapter)
    adapter.uid = "grpo_fast_sync"
    adapter.config = config
    adapter.base_hf_config = hf_ns
    adapter.load_config = LoadConfig()
    adapter.lora_backend = None
    if hasattr(config, "get_scaling"):
        adapter.scaling = config.get_scaling("")
    else:
        adapter.scaling = float(config_dict.get("lora_alpha", 64)) / max(
            int(config_dict.get("r", 32)), 1
        )
    object.__setattr__(adapter, "base_model", None)
    object.__setattr__(adapter, "_moe_is_gated_by_layer", {})
    adapter.layers = [LoRALayer(config, hf_ns) for _ in range(int(hf_ns.num_hidden_layers))]
    adapter.embedding_layers = {}
    adapter.added_tokens_embeddings = {}
    adapter._preserve_tensor_device = True
    adapter.initialize_weights_from_tensors(
        tensor_dict,
        preserve_tensor_device=True,
    )

    result: dict[str, torch.Tensor] = {}
    for layer in adapter.layers:
        result.update(layer.weights)
    result.update(adapter.embedding_layers)
    result.update(adapter.added_tokens_embeddings)
    return sorted(result.items(), key=lambda item: item[0])


def _qwen_serving_adapter_view(
    tensors: Iterable[tuple[str, torch.Tensor]],
    *,
    peft_config: Any = None,
    hf_config: Any = None,
) -> list[tuple[str, torch.Tensor]]:
    """Map PEFT Qwen3.x LoRA names to SGLang fused serving targets."""
    try:
        return _qwen_serving_adapter_view_sglang(
            tensors,
            peft_config=peft_config,
            hf_config=hf_config,
        )
    except Exception as exc:
        logger.warning(
            "SGLang LoRA normalization failed (%s); using local fallback",
            exc,
        )
        return _qwen_local_serving_adapter_view(tensors, hf_config=hf_config)


def _materialize_text_tensors(
    weights: Iterable[tuple[str, torch.Tensor]],
    model_type: str | None = None,
    *,
    peft_config: Any = None,
    hf_config: Any = None,
) -> list[tuple[str, torch.Tensor]]:
    """Fast-sync payload: the slow path's tensors (same names, same preprocessing).

    The SGLang receiver (``prepare_lora_adapter_in_place``) runs
    ``LoRAAdapter.initialize_weights_from_tensors`` on the received tensors, i.e.
    the same canonicalization (packed experts), q/k/v, in_proj_qkvz / in_proj_ba
    and gate_up stacking the slow path's ``load_lora_adapter_from_tensors`` runs,
    followed by the same ``load_lora_weight_to_buffer``. Pre-normalizing here (as
    earlier versions did for Qwen) made the receiver stack a second time
    (in_proj_qkvz A repeated 4x twice -> "rank 128 exceeds buffer rank 32").
    Gemma keeps the text-tower filter (vision LoRA is skipped by the text-only
    SGLang model either way; ``should_load_lora_weight``).
    """
    from sglang.srt.weight_sync.utils import _preprocess_tensor_for_update_weights

    processed = [
        (name, _preprocess_tensor_for_update_weights(_to_full_tensor(tensor).detach()))
        for name, tensor in weights
    ]
    if model_type and "gemma" in model_type.lower():
        from sglang.srt.weight_sync.lora_fast_sync import gemma4_text_serving_adapter_view

        return gemma4_text_serving_adapter_view(processed)
    return processed


def _get_server_tp_size(server_adapter: Any) -> int:
    try:
        # try engine server_args
        eng = getattr(server_adapter, "_engine", None)
        if eng is not None and hasattr(eng, "server_args"):
            v = getattr(eng.server_args, "tp_size", None)
            if v is not None:
                return int(v)
    except Exception:
        pass
    try:
        v = getattr(getattr(server_adapter, "config", None), "tensor_model_parallel_size", None)
        if v is not None:
            return int(v)
    except Exception:
        pass
    return -1


def _tp_devices(server_adapter: Any, flat: torch.Tensor) -> list[torch.device]:
    tp_size = int(server_adapter.config.tensor_model_parallel_size)
    if int(server_adapter.config.data_parallel_size) != 1:
        raise ValueError("Gemma 4 CUDA-IPC fast sync currently requires rollout DP=1.")
    raw_local = os.environ.get("RAY_LOCAL_WORLD_SIZE", "")
    try:
        local_world_size = int(raw_local) if raw_local else 0
    except Exception:
        local_world_size = 0
    visible = torch.cuda.device_count()
    if local_world_size == 0 and visible >= tp_size:
        local_world_size = tp_size
        logger.info(
            f"Inferred RAY_LOCAL_WORLD_SIZE={local_world_size} from visible={visible} (env missing)"
        )
    if int(getattr(server_adapter, "node_rank", 0)) != 0 or local_world_size < tp_size:
        raise ValueError(
            "Gemma 4 CUDA-IPC fast sync currently requires every TP rank on "
            f"one node; tp_size={tp_size}, local_world_size={local_world_size}."
        )
    first_device = flat.device.index
    if first_device is None:
        try:
            first_device = torch.cuda.current_device()
        except Exception:
            first_device = 0
    last_device = first_device + tp_size
    if visible == 0:
        raise RuntimeError(
            "Gemma 4 fast sync: no CUDA devices visible. Set "
            "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 and ensure "
            "CUDA_VISIBLE_DEVICES includes all TP ranks."
        )
    if last_device > visible:
        raise RuntimeError(
            "Gemma 4 fast sync needs every TP GPU visible in the trainer "
            f"process; need CUDA devices [{first_device}, {last_device}), but "
            f"only {visible} are visible. Set "
            "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1."
        )
    return [torch.device("cuda", index=index) for index in range(first_device, last_device)]


def _ep_devices_for_rank(
    server_adapter: Any, flat: torch.Tensor, ep_rank: int
) -> list[torch.device]:
    # per-EP rank single device; fallback to TP devices if not sharded
    try:
        first = flat.device.index
        if first is None:
            first = torch.cuda.current_device()
    except Exception:
        first = 0
    # ep_rank device is first + ep_rank (assume contiguous)
    visible = torch.cuda.device_count()
    idx = first + int(ep_rank)
    if idx >= visible:
        idx = first  # fallback
    return [torch.device("cuda", index=idx)]


def _group_tensors_by_ep(
    tensors: list[tuple[str, torch.Tensor]], ep_size: int
) -> tuple[list[tuple[str, torch.Tensor]], dict[int, list[tuple[str, torch.Tensor]]]]:
    dense: list[tuple[str, torch.Tensor]] = []
    groups: dict[int, list[tuple[str, torch.Tensor]]] = {r: [] for r in range(ep_size)}
    has_expert = False
    for name, t in tensors:
        if ep_size > 1 and _is_expert_lora(name):
            eid = _expert_id_from_name(name)
            if eid is not None:
                has_expert = True
                rank = int(eid) % int(ep_size)
                groups[rank].append((name, t))
            else:
                # unknown expert id: round-robin by hash to balance
                has_expert = True
                rank = hash(name) % int(ep_size)
                groups[rank].append((name, t))
        else:
            dense.append((name, t))
    if not has_expert:
        # no expert tensors -> all dense, no per-EP groups needed
        return dense, {}
    # prune empty groups
    groups = {k: v for k, v in groups.items() if v}
    return dense, groups


async def _submit_fast_sync_request(
    server_adapter: Any,
    state: Gemma4FastSyncState,
    *,
    ep_size: int,
    label: str,
) -> dict[str, Any]:
    try:
        tp_dbg = int(getattr(server_adapter.config, "tensor_model_parallel_size", 0) or 0)
    except Exception:
        tp_dbg = -1
    logger.warning(
        "Fast sync %s request version=%s tp=%s ep=%s handles=%s events=%s",
        label,
        state.request["version"],
        tp_dbg,
        ep_size,
        len(state.request.get("cuda_ipc_handles", [])),
        len(state.request.get("cuda_ipc_event_handles", [])),
    )
    try:
        response = await server_adapter._engine._make_async_request(
            "update_lora_adapter_from_distributed",
            state.request.copy(),
        )
    except Exception as exc:
        msg = str(exc)
        try:
            if hasattr(exc, "status"):
                msg = f"status={exc.status} message={getattr(exc, 'message', exc)}"
            body = getattr(exc, "message", None)
            if body and body not in msg:
                msg = f"{msg} body={body}"
        except Exception:
            pass
        logger.error(
            "Fast sync %s 400 detail: tp=%s ep=%s handles=%s version=%s error=%s",
            label,
            tp_dbg,
            ep_size,
            len(state.request.get("cuda_ipc_handles", [])),
            state.request.get("version"),
            msg,
        )
        active = _parse_active_version_from_error(msg)
        if active is not None:
            _set_server_lora_version(server_adapter, active)
        raise
    if not response.get("success", False):
        detail = str(response.get("error_message") or response)
        active = _parse_active_version_from_error(detail)
        if active is not None:
            _set_server_lora_version(server_adapter, active)
        raise RuntimeError(f"SGLang Gemma 4 fast sync ({label}) failed: {response}")

    try:
        applied = int(response.get("version", state.request["version"]))
    except (TypeError, ValueError):
        applied = int(state.request["version"])
    state.version = applied
    _set_server_lora_version(server_adapter, applied)
    return response


async def _fast_update(
    server_adapter: Any,
    tensors: list[tuple[str, torch.Tensor]],
    peft_config: Any,
    global_steps: int | None,
    config_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from sglang.srt.weight_sync.lora_fast_sync import (
        prepare_lora_fast_sync,
        refresh_cuda_ipc_lora_buckets,
        refresh_lora_fast_sync_bucket,
        replicate_lora_bucket_for_cuda_ipc,
    )
    from verl.workers.rollout.sglang_rollout.utils import SGLANG_LORA_NAME

    ep_size = _get_ep_size(server_adapter)
    if ep_size > 1:
        dense, groups = _group_tensors_by_ep(tensors, ep_size)
        logger.warning(
            "EP mode ep_size=%s dense=%s groups=%s — using single-flat TP sync for compatibility "
            "(FSDP+EP hybrid: dense gathered via full_tensor, experts sliced by SGLang EP at runtime)",
            ep_size,
            len(dense),
            len(groups),
        )
        label = f"EP fallback TP ep_size={ep_size} dense={len(dense)} groups={len(groups)}"
    else:
        label = "TP"

    state: Gemma4FastSyncState | None = getattr(
        server_adapter,
        "_grpo_gemma4_fast_sync_state",
        None,
    )
    from grpo_library.patches.lora_fast_collect import non_expandable_segments

    prof = LAST_FAST_SYNC_PROFILE
    t0 = time.perf_counter()
    next_version = _resolve_next_fast_sync_version(server_adapter, state, global_steps)
    if state is None:
        if config_dict is None:
            config_dict = peft_config_to_dict(peft_config)
        # Persistent IPC buckets from non-expandable segments: exportable with
        # cudaIpcGetMemHandle, no pidfd_getfd (docker SYS_PTRACE) on the server side.
        with non_expandable_segments(restore=None):
            flat, request = prepare_lora_fast_sync(
                lora_name=SGLANG_LORA_NAME,
                version=next_version,
                config_dict=config_dict,
                tensors=tensors,
                transport_layout="cuda_ipc",
                replacement_mode="inplace",
                device=tensors[0][1].device,
            )
            buckets, request["cuda_ipc_handles"] = replicate_lora_bucket_for_cuda_ipc(
                flat,
                _tp_devices(server_adapter, flat),
            )
        state = Gemma4FastSyncState(
            flat=flat,
            request=request,
            buckets=buckets,
            version=next_version,
        )
        server_adapter._grpo_gemma4_fast_sync_state = state
    else:
        refresh_lora_fast_sync_bucket(state.flat, tensors, state.request)
        state.version = next_version

    state.request["version"] = str(next_version)
    ipc_events, state.request["cuda_ipc_event_handles"] = refresh_cuda_ipc_lora_buckets(
        state.buckets,
        source=state.flat,
    )
    state._ipc_events = ipc_events
    _cuda_sync()
    t1 = time.perf_counter()
    prof["pack"] = t1 - t0

    try:
        response = await _submit_fast_sync_request(
            server_adapter,
            state,
            ep_size=ep_size,
            label=label,
        )
    except Exception:
        active = _get_server_lora_version(server_adapter)
        if active is None:
            raise
        retry_version = _resolve_next_fast_sync_version(server_adapter, state, global_steps)
        if retry_version <= active:
            raise
        logger.warning(
            "Retrying fast sync after version conflict: active=%s retry=%s",
            active,
            retry_version,
        )
        state.version = retry_version
        state.request["version"] = str(retry_version)
        ipc_events, state.request["cuda_ipc_event_handles"] = refresh_cuda_ipc_lora_buckets(
            state.buckets,
            source=state.flat,
        )
        state._ipc_events = ipc_events
        response = await _submit_fast_sync_request(
            server_adapter,
            state,
            ep_size=ep_size,
            label=f"{label} retry",
        )

    t2 = time.perf_counter()
    prof["post"] = t2 - t1
    await server_adapter._engine.flush_cache()
    if global_steps is not None:
        await server_adapter.server_actor.set_global_steps.remote(global_steps)
    prof["flush"] = time.perf_counter() - t2
    prof["bytes"] = int(state.flat.numel() * state.flat.element_size())
    prof["tensors"] = len(tensors)
    for key in ("transfer_ms", "materialize_ms"):
        prof[key] = response.get(key)
    logger.info(
        "Gemma 4 fast sync (%s) version=%s bytes=%s transfer_ms=%s materialize_ms=%s",
        label,
        response.get("version"),
        response.get("bytes_received"),
        response.get("transfer_ms"),
        response.get("materialize_ms"),
    )
    return response


def install_verl_gemma4_fast_sync() -> None:
    from verl.workers.rollout.sglang_rollout.sglang_rollout import ServerAdapter

    if getattr(ServerAdapter, "_grpo_gemma4_fast_sync_installed", False):
        return

    original_update_weights = ServerAdapter.update_weights

    async def update_weights(self, weights, global_steps: int | None = None, **kwargs):
        mode = get_sync_mode(self.model_config)
        if mode != "fast":
            return await original_update_weights(
                self,
                weights,
                global_steps=global_steps,
                **kwargs,
            )
        if not is_gemma4_model(self.model_config):
            try:
                hf = getattr(self.model_config, "hf_config", None)
                mt = str(getattr(hf, "model_type", "")).lower() if hf else ""
                if "moe" not in mt and "qwen" not in mt and "gemma" not in mt:
                    raise ValueError(
                        f"model.lora.sync_mode=fast is currently restricted to MoE models, got {mt}"
                    )
                import logging

                logging.getLogger(__name__).warning(
                    f"Using generic fast sync for non-Gemma model {mt} (experimental)"
                )
            except Exception as e:
                raise ValueError(
                    "model.lora.sync_mode=fast is currently restricted to Gemma 4."
                ) from e
        if self.model_config.lora.get("merge", False):
            raise ValueError("Gemma 4 fast sync requires model.lora.merge=false.")
        peft_config = kwargs.get("peft_config")
        base_sync_done = bool(kwargs.get("base_sync_done", False))
        strict = os.environ.get("GRPO_GEMMA_FAST_STRICT", "1").lower() not in ("0", "false", "no")
        if peft_config is None or not base_sync_done:
            if mode == "fast" and strict:
                raise ValueError(
                    f"Gemma 4 fast sync requires base_sync_done and peft_config (got peft_config={peft_config!r}, base_sync_done={base_sync_done})"
                )
            return await original_update_weights(
                self,
                weights,
                global_steps=global_steps,
                **kwargs,
            )

        await self._init_server_adapter()
        if self.device_mesh["infer_tp"].get_local_rank() != 0:
            return None

        prof = LAST_FAST_SYNC_PROFILE
        prof.clear()
        self._grpo_fast_sync_calls = int(getattr(self, "_grpo_fast_sync_calls", 0)) + 1
        prof["step"] = (
            global_steps if global_steps is not None else f"call{self._grpo_fast_sync_calls}"
        )
        t0 = time.perf_counter()
        try:
            mt = str(getattr(getattr(self.model_config, "hf_config", None), "model_type", "") or "")
        except Exception:
            mt = ""
        # ``weights`` is a one-shot generator: drain it once and reuse the list for the
        # slow-path calls below (earlier versions registered an empty adapter here).
        raw = list(weights)
        tensors = _materialize_text_tensors(
            raw,
            model_type=mt,
            peft_config=peft_config,
            hf_config=getattr(self.model_config, "hf_config", None),
        )
        _cuda_sync()
        prof["materialize"] = time.perf_counter() - t0

        async def _slow(label: str):
            t_slow = time.perf_counter()
            result = await original_update_weights(
                self,
                iter(_ipc_shareable_copies(raw)),
                global_steps=global_steps,
                **kwargs,
            )
            prof["mode"] = label
            prof["slow"] = time.perf_counter() - t_slow
            return result

        if not getattr(self, "_grpo_gemma4_adapter_registered", False):
            try:
                result = await _slow("register(slow)")
                self._grpo_gemma4_adapter_registered = True
                _set_server_lora_version(self, None)
                logger.info(
                    "Registered initial Gemma 4 adapter; subsequent updates use CUDA-IPC in-place replacement."
                )
                return result
            except Exception as e:
                logger.warning(f"Gemma 4 initial slow-sync fallback due to: {e}")
                self._grpo_gemma4_adapter_registered = True
                _set_server_lora_version(self, None)
                raise

        strict = os.environ.get("GRPO_GEMMA_FAST_STRICT", "1").lower() not in ("0", "false", "no")
        fallback_allowed = os.environ.get("GRPO_GEMMA_FAST_FALLBACK", "0").lower() in (
            "1",
            "true",
            "yes",
        )
        try:
            result = await _fast_update(
                self,
                tensors,
                peft_config,
                global_steps,
                config_dict=_slow_path_config_dict(self, peft_config),
            )
            prof["mode"] = "fast"
        except Exception as e:
            if strict and not fallback_allowed:
                logger.error(f"Gemma 4 fast sync failed (strict mode, no fallback): {e}")
                raise
            logger.warning(
                f"Gemma 4 fast sync failed ({e}); falling back to slow sync for this step."
            )
            # Slow reload resets the server adapter metadata; keep IPC buckets but
            # clear the tracked fast-sync version so the next attempt starts clean.
            _set_server_lora_version(self, None)
            if hasattr(self, "_grpo_gemma4_fast_sync_states"):
                try:
                    delattr(self, "_grpo_gemma4_fast_sync_states")
                except Exception:
                    pass
            return await _slow("fallback(slow)")
        if self._grpo_fast_sync_calls in _parity_steps():
            n = self._grpo_fast_sync_calls
            logger.warning(
                "fast sync parity: re-loading sync call %s adapter through the slow path", n
            )
            print(
                f"[grpo] fast-sync parity: sync call {n} fast update done; slow reload of the same adapter",
                flush=True,
            )
            _set_server_lora_version(self, None)
            await _slow("fast+parity(slow)")
        return result

    ServerAdapter.update_weights = update_weights
    ServerAdapter._grpo_gemma4_fast_sync_installed = True
    ServerAdapter._grpo_gemma4_original_update_weights = original_update_weights
