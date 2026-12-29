"""Unit tests for the worker-side runtime patches (on-policy skip, dynamic-batch
micro-batch sync, LoRA-only checkpoint filter) and related launcher overrides."""

from __future__ import annotations

import os
import socket
from types import SimpleNamespace

import pytest
import torch

omegaconf = pytest.importorskip("omegaconf")
OmegaConf = omegaconf.OmegaConf


def _trainer_cfg(**algorithm):
    return OmegaConf.create(
        {
            "actor_rollout_ref": {"actor": {"ppo_epochs": 1, "ppo_mini_batch_size": 32}},
            "data": {"train_batch_size": 32},
            "algorithm": {"use_kl_in_reward": False, **algorithm},
        }
    )


def test_on_policy_truth_table():
    from grpo_library.patches.on_policy import is_on_policy

    assert is_on_policy(_trainer_cfg())
    assert is_on_policy(_trainer_cfg(rollout_correction={"bypass_mode": False, "rollout_is": None}))
    # KL-in-reward and rollout correction read old_log_probs: must not skip.
    assert not is_on_policy(_trainer_cfg(use_kl_in_reward=True))
    assert not is_on_policy(_trainer_cfg(rollout_correction={"rollout_is": "token"}))
    assert not is_on_policy(_trainer_cfg(rollout_correction={"bypass_mode": True}))
    assert not is_on_policy(_trainer_cfg(filter_groups={"enable": True}))
    cfg = _trainer_cfg()
    cfg.actor_rollout_ref.actor.ppo_mini_batch_size = 16  # two mini-batches
    assert not is_on_policy(cfg)
    cfg = _trainer_cfg()
    cfg.actor_rollout_ref.actor.ppo_epochs = 2
    assert not is_on_policy(cfg)


def test_lora_ckpt_key_filter_keeps_all_trainables():
    from grpo_library.patches.lora_ckpt import _is_lora_key

    assert _is_lora_key("base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight")
    assert _is_lora_key("base_model.model.embed_tokens.lora_embedding_A.default")
    assert _is_lora_key("base_model.model.lm_head.modules_to_save.default.weight")
    assert not _is_lora_key("base_model.model.layers.0.self_attn.q_proj.base_layer.weight")
    assert not _is_lora_key("base_model.model.layers.0.mlp.experts.gate_up_proj")


class _TinyLoraLinear(torch.nn.Module):
    """PEFT-like key layout: ``base_layer.*`` frozen, ``lora_A/lora_B`` trainable."""

    def __init__(self) -> None:
        super().__init__()
        self.base_layer = torch.nn.Linear(4, 4)
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(4, 2, bias=False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 4, bias=False)})


def _lora_only_state(model: torch.nn.Module) -> dict:
    from grpo_library.patches.lora_ckpt import _is_lora_key

    return {k: v.clone() + 1 for k, v in model.state_dict().items() if _is_lora_key(k)}


def test_lora_ckpt_lenient_load_accepts_missing_base_keys():
    from grpo_library.patches.lora_ckpt import _lenient_load

    model = _TinyLoraLinear()
    base_before = model.base_layer.weight.detach().clone()
    state = _lora_only_state(model)
    with _lenient_load(model):
        result = model.load_state_dict(state)
    assert "load_state_dict" not in vars(model)  # instance shadow removed
    assert sorted(result.missing_keys) == ["base_layer.bias", "base_layer.weight"]
    torch.testing.assert_close(model.lora_A["default"].weight, state["lora_A.default.weight"])
    torch.testing.assert_close(model.base_layer.weight, base_before)


def test_lora_ckpt_lenient_load_rejects_missing_lora_or_unexpected_keys():
    from grpo_library.patches.lora_ckpt import _lenient_load

    model = _TinyLoraLinear()
    state = _lora_only_state(model)
    del state["lora_B.default.weight"]
    with _lenient_load(model), pytest.raises(RuntimeError, match="1 missing adapter keys"):
        model.load_state_dict(state)
    assert "load_state_dict" not in vars(model)

    state = _lora_only_state(model)
    state["renamed.lora_A.default.weight"] = state.pop("lora_A.default.weight")
    with _lenient_load(model), pytest.raises(RuntimeError, match="1 unexpected keys"):
        model.load_state_dict(state)


def test_logger_always_writes_metrics_file():
    from grpo_library.launcher import _logger_config

    for mode in ("disabled", "offline"):
        cfg = SimpleNamespace(logging=SimpleNamespace(wandb_mode=mode, wandb_enabled=False))
        assert '"file"' in _logger_config(cfg)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _micro_batch_count_worker(rank: int, world: int, port: int, patched: bool, out):
    import torch.distributed as dist
    from tensordict import TensorDict

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    from verl.utils import seqlen_balancing as sb

    # Force CPU all_reduce device for the gloo test.
    sb.get_device_name = lambda: "cpu"
    if patched:
        from grpo_library.patches.dynamic_bsz_sync import install_dynamic_bsz_sync

        install_dynamic_bsz_sync()
    # rank 0: 8x400 tokens -> 4 micro-batches at 1024; rank 1: 8x50 tokens -> 1.
    seqlen = 400 if rank == 0 else 50
    mask = torch.zeros(8, 512, dtype=torch.long)
    mask[:, :seqlen] = 1
    batch = TensorDict(
        {"input_ids": torch.ones(8, 512, dtype=torch.long), "attention_mask": mask}, batch_size=[8]
    )
    micro, _ = sb.rearrange_micro_batches(batch, max_token_len=1024)
    out[rank] = len(micro)
    dist.destroy_process_group()


@pytest.mark.parametrize("patched", [False, True])
def test_dynamic_bsz_micro_batch_count_synced(patched):
    pytest.importorskip("verl")
    pytest.importorskip("tensordict")
    import torch.multiprocessing as mp

    manager = mp.Manager()
    out = manager.dict()
    mp.spawn(_micro_batch_count_worker, args=(2, _free_port(), patched, out), nprocs=2, join=True)
    if patched:
        assert out[0] == out[1] == 4  # ceil(8*400/1024) on rank 0, synced to rank 1
    else:
        assert out[0] != out[1]  # the upstream bug this patch fixes (FSDP deadlock)
