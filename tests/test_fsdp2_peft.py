"""FSDP2 + PEFT: verl's ABC ``FSDPModule`` shim vs PEFT tuner layers (patches/fsdp.py)."""

from __future__ import annotations

import socket
from abc import ABC

import pytest
import torch
from torch import nn


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_class_swap_probe_matches_python_layout_rules():
    fsdp_utils = pytest.importorskip("verl.utils.fsdp_utils")
    from grpo_library.patches.fsdp import _class_swap_ok

    plain = fsdp_utils.fully_shard_module.FSDPModule

    class FSDPModuleABC(ABC, plain):  # what verl's maybe_patch_fsdp_module installs
        pass

    class AbcFirst(ABC, nn.Module):  # the transformers case verl's shim exists for
        pass

    class AbcLast(nn.Module, ABC):  # PEFT's layout: lora.Linear(nn.Module, LoraLayer -> ABC)
        pass

    assert not _class_swap_ok(plain, AbcFirst) and _class_swap_ok(FSDPModuleABC, AbcFirst)
    assert _class_swap_ok(plain, AbcLast) and not _class_swap_ok(FSDPModuleABC, AbcLast)


def _apply_fsdp2_worker(rank, port, patched, out):
    import os

    import torch.distributed as dist
    import verl.utils.fsdp_utils as fsdp_utils
    from peft import LoraConfig, TaskType, get_peft_model
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FSDPModule
    from transformers import Qwen3Config, Qwen3ForCausalLM

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=1)
    try:
        from grpo_library.patches import fsdp as fsdp_patches

        if patched in ("class_swap", "both"):
            fsdp_patches._apply_fsdp2_peft_class_swap_patch(fsdp_utils)
        if patched == "both":
            fsdp_patches._apply_fsdp2_nested_target_patch(fsdp_utils)
        cfg = Qwen3Config(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            tie_word_embeddings=False,
        )
        torch.manual_seed(0)
        model = get_peft_model(
            Qwen3ForCausalLM(cfg),
            # verl's all-linear-and-embedding: LoRA on lm_head and embed_tokens too
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=4,
                lora_alpha=8,
                target_modules=["q_proj", "v_proj", "embed_tokens", "lm_head"],
            ),
        )
        ids = torch.randint(0, cfg.vocab_size, (1, 16))
        ref = model(input_ids=ids).logits.detach()
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("fsdp",))
        try:
            fsdp_utils.apply_fsdp2(model, {"mesh": mesh}, {})
        except (TypeError, KeyError) as e:
            out["error"] = str(e)
            return
        head = model.base_model.model.lm_head
        embed = model.base_model.model.model.embed_tokens
        out["head_fsdp"] = isinstance(head, FSDPModule)
        out["embed_fsdp"] = isinstance(embed, FSDPModule)
        out["max_diff"] = (model(input_ids=ids).logits.detach() - ref).abs().max().item()
        out["plain_restored"] = fsdp_utils.fully_shard_module.FSDPModule is FSDPModule
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("patched", ["none", "class_swap", "both"])
def test_apply_fsdp2_on_peft_lm_head(patched):
    pytest.importorskip("verl")
    pytest.importorskip("peft")
    import torch.multiprocessing as mp

    manager = mp.Manager()
    out = manager.dict()
    mp.spawn(_apply_fsdp2_worker, args=(_free_port(), patched, out), nprocs=1, join=True)
    if patched == "none":
        # Upstream bug 1: verl's ABC FSDPModule cannot be swapped onto a PEFT layer.
        assert "object layout differs" in out.get("error", ""), dict(out)
        return
    if patched == "class_swap":
        # Upstream bug 2: embed_tokens.base_layer is sharded again after embed_tokens.
        assert "mesh_dim_names" in out.get("error", ""), dict(out)
        return
    assert "error" not in out, dict(out)
    assert out["head_fsdp"] and out["embed_fsdp"]
    assert out["plain_restored"]
    assert out["max_diff"] < 1e-5


def test_outermost_only_keeps_disjoint_targets_unchanged():
    from grpo_library.patches.fsdp import _outermost_only

    inner = nn.Linear(2, 2)
    outer = nn.Sequential(inner)
    other = nn.Linear(2, 2)
    assert _outermost_only([outer, other]) == [outer, other]
    assert _outermost_only([outer, inner, other]) == [outer, other]
    assert _outermost_only([inner, outer]) == [outer]
