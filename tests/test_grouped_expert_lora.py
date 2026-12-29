"""GPU parity test: routed grouped-GEMM expert LoRA vs PEFT delta materialization."""

from __future__ import annotations

import pytest
import torch
from torch import nn

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (_grouped_mm)")


@pytest.fixture
def install_grouped(monkeypatch: pytest.MonkeyPatch):
    """Return an installer for the grouped-expert patch; undo it after the test."""
    from peft.tuners.lora.layer import ParamWrapper

    from grpo_library.patches import grouped_expert_lora as gel

    # monkeypatch records the originals now and restores them at teardown, even
    # though install_grouped_expert_lora() overwrites them with plain setattr.
    monkeypatch.setattr(ParamWrapper, "forward", ParamWrapper.forward)
    # Pre-seed so install keeps this forward as the fallback; removed at teardown.
    monkeypatch.setattr(ParamWrapper, "_grpo_orig_forward", ParamWrapper.forward, raising=False)
    monkeypatch.setattr(
        ParamWrapper,
        "_verl_fsdp_safe_forward_enabled",
        getattr(ParamWrapper, "_verl_fsdp_safe_forward_enabled", False),
        raising=False,
    )
    monkeypatch.setattr(gel, "_INSTALLED", False)
    monkeypatch.setenv("GRPO_GROUPED_EXPERT_LORA", "1")
    return gel.install_grouped_expert_lora


class Gemma4TextExperts(nn.Module):  # name must match the patch's allow-list
    def __init__(self, num_experts: int, hidden: int, inter: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden
        self.intermediate_dim = inter
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, hidden) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter) * 0.05)
        self.act_fn = nn.GELU(approximate="tanh")

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        expert_mask = nn.functional.one_hot(top_k_index, num_classes=self.num_experts).permute(
            2, 1, 0
        )
        for expert_idx in range(self.num_experts):
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            if token_idx.numel() == 0:
                continue
            current = hidden_states[token_idx]
            gate, up = nn.functional.linear(current, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current = nn.functional.linear(self.act_fn(gate) * up, self.down_proj[expert_idx])
            current = current * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, current.to(final.dtype))
        return final


class Block(nn.Module):
    def __init__(self, e, h, f):
        super().__init__()
        self.experts = Gemma4TextExperts(e, h, f)
        self.lin = nn.Linear(h, h)

    def forward(self, x, idx, w):
        return self.lin(self.experts(x, idx, w))


def _build(seed: int):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    model = Block(8, 64, 96).cuda().to(torch.bfloat16)
    cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["lin"],
        target_parameters=["experts.gate_up_proj", "experts.down_proj"],
        lora_dropout=0.0,
        init_lora_weights=False,
    )
    peft = get_peft_model(model, cfg, autocast_adapter_dtype=False).to(torch.bfloat16)
    return peft


def _run(peft, x, idx, w):
    out = peft(x, idx, w)
    loss = out.float().square().mean()
    loss.backward()
    grads = {
        n: p.grad.detach().float().clone() for n, p in peft.named_parameters() if p.requires_grad
    }
    peft.zero_grad(set_to_none=True)
    return out.detach().float(), grads


def test_routed_matches_peft_reference(install_grouped):
    from peft.tuners.lora.layer import ParamWrapper

    from grpo_library.patches import grouped_expert_lora as gel

    torch.manual_seed(0)
    tokens, h, k = 256, 64, 2
    x = torch.randn(tokens, h, device="cuda", dtype=torch.bfloat16)
    idx = torch.stack([torch.randperm(8, device="cuda")[:k] for _ in range(tokens)])
    w = torch.softmax(torch.randn(tokens, k, device="cuda"), dim=-1).to(torch.bfloat16)

    ref_model = _build(1)
    ref_out, ref_grads = _run(ref_model, x, idx, w)

    install_grouped()
    assert ParamWrapper.forward is gel._param_wrapper_forward
    new_model = _build(1)
    new_out, new_grads = _run(new_model, x, idx, w)

    torch.testing.assert_close(new_out, ref_out, atol=3e-2, rtol=3e-2)
    assert ref_grads.keys() == new_grads.keys()
    for name in ref_grads:
        a, b = ref_grads[name], new_grads[name]
        assert torch.isfinite(b).all(), name
        cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
        assert cos > 0.98, f"{name}: cos={cos:.4f}"
        rel = (a - b).norm() / (a.norm() + 1e-6)
        assert rel < 0.1, f"{name}: rel_err={rel:.4f}"


def test_disable_adapters_falls_back_to_base(install_grouped):
    x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
    idx = torch.stack([torch.randperm(8, device="cuda")[:2] for _ in range(64)])
    w = torch.softmax(torch.randn(64, 2, device="cuda"), dim=-1).to(torch.bfloat16)
    model = _build(3)
    with torch.no_grad(), model.disable_adapter():
        ref = model(x, idx, w).float()
    install_grouped()
    with torch.no_grad(), model.disable_adapter():
        out = model(x, idx, w).float()
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
