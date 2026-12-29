"""Parity of the LoRA-aware fused log-prob path vs PEFT's materialized logits.

CPU tests use verl's torch backend (``FusedLinearForPPO``) in fp32; the CUDA test
uses the Triton ``linear_cross_entropy`` kernel in bf16. Tolerances:
  * fp32 CPU: log-probs / entropy atol 1e-5; grads rtol 1e-4 + atol 1e-5 * max|grad|.
  * bf16 CUDA triton: log-probs / entropy atol 2e-2 vs an fp32 reference, grads cosine > 0.999.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
from torch import nn

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from grpo_library.patches import fused_lora_logprobs as flp

VERL_ROOT = Path(__file__).resolve().parents[1] / ".deps" / "verl"


@pytest.fixture(autouse=True, scope="module")
def _verl_torch_functional():
    """Make ``verl.utils.experimental.torch_functional`` importable without ray.

    ``import verl`` pulls in ray; the torch backend itself only needs torch. When
    verl is not importable (host dev env), load that single file by path.
    """
    try:
        import verl.utils.experimental.torch_functional  # noqa: F401
    except ImportError:  # ``import verl`` -> ray missing
        have_verl = False
    else:
        have_verl = True
    if have_verl:
        yield
        return
    path = VERL_ROOT / "verl" / "utils" / "experimental" / "torch_functional.py"
    if not path.is_file():
        pytest.skip("verl torch_functional not available")
    saved = {k: sys.modules.get(k) for k in ("verl", "verl.utils", "verl.utils.experimental")}
    for name in saved:
        sys.modules[name] = types.ModuleType(name)
    spec = importlib.util.spec_from_file_location("verl.utils.experimental.torch_functional", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["verl.utils.experimental.torch_functional"] = mod
    yield
    sys.modules.pop("verl.utils.experimental.torch_functional", None)
    for name, value in saved.items():
        if value is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = value


VOCAB, HIDDEN, RANK = 300, 64, 8


def _tiny_model(tie: bool = False, dtype=torch.float32):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=tie,
    )
    return LlamaForCausalLM(cfg).to(dtype)


def _peft(
    model, dropout=0.0, modules_to_save=None, use_dora=False, exclude_head=False, tie_guard=True
):
    from peft import LoraConfig, get_peft_model

    # Same resolution as verl's ``all-linear-and-embedding``.
    targets = [
        n
        for n, m in model.named_modules()
        if n and isinstance(m, (nn.Linear, nn.Embedding)) and not (exclude_head and n == "lm_head")
    ]
    cfg = LoraConfig(
        r=RANK,
        lora_alpha=16,
        target_modules=targets,
        lora_dropout=dropout,
        bias="none",
        use_dora=use_dora,
        modules_to_save=modules_to_save,
        # verl default is True; PEFT 0.19 then re-homes an *untied* modules_to_save lm_head
        # onto embed_tokens, so the modules_to_save test turns it off to train lm_head itself.
        ensure_weight_tying=tie_guard,
    )
    pm = get_peft_model(model, cfg, autocast_adapter_dtype=False)
    torch.manual_seed(1)
    with torch.no_grad():  # PEFT inits B = 0; a nonzero B is the case that matters
        for n, p in pm.named_parameters():
            if "lora_B" in n or "lora_embedding_B" in n:
                p.normal_(0, 0.2)
    return pm


def _lm_head(pm):
    return pm.base_model.model.lm_head


def _hidden(pm, ids):
    return pm.base_model.model.model(input_ids=ids).last_hidden_state


def _reference(pm, ids, labels, temperature):
    logits = pm(input_ids=ids).logits.float() / temperature
    logp = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    ent = torch.logsumexp(logits, -1) - (logits.softmax(-1) * logits).sum(-1)
    return logp, ent


def _fused(pm, ids, labels, temperature, pad_to=1):
    if pad_to == 1:
        return flp.fused_lm_head_logprobs(
            _lm_head(pm), _hidden(pm, ids), labels, temperature, "torch"
        )
    # Exercise the zero padding used for triton's 128-alignment with the torch kernel.
    from verl.utils.experimental.torch_functional import FusedLinearForPPO

    hp, wp = flp.lora_augmented_operands(_lm_head(pm), _hidden(pm, ids), pad_to=pad_to)
    assert hp.shape[-1] % pad_to == 0
    return FusedLinearForPPO()(hp, wp, labels, temperature)


def _loss(logp, ent):
    # Distinct per-token weights so grads are not symmetric; entropy term included.
    w = torch.linspace(0.5, 1.5, logp.numel(), device=logp.device).view_as(logp)
    return (w * logp).sum() + 0.3 * (w.flip(-1) * ent).sum()


def _grads(pm):
    return {
        n: p.grad.detach().clone()
        for n, p in pm.named_parameters()
        if p.requires_grad and p.grad is not None
    }


def _compare(pm, ids, temperature=0.7, pad_to=1, atol=1e-5, seed=None):
    labels = torch.roll(ids, -1, -1)
    pm.zero_grad(set_to_none=True)
    if seed is not None:
        torch.manual_seed(seed)
    ref_lp, ref_ent = _reference(pm, ids, labels, temperature)
    _loss(ref_lp, ref_ent).backward()
    ref_g = _grads(pm)

    pm.zero_grad(set_to_none=True)
    if seed is not None:
        torch.manual_seed(seed)
    lp, ent = _fused(pm, ids, labels, temperature, pad_to)
    _loss(lp, ent).backward()
    got_g = _grads(pm)

    torch.testing.assert_close(lp.float(), ref_lp, atol=atol, rtol=0)
    torch.testing.assert_close(ent.float(), ref_ent, atol=atol, rtol=0)
    assert set(got_g) == set(ref_g) and ref_g
    for name in ref_g:
        # atol scaled by the tensor's own magnitude: fp32 cancellation in single elements
        atol = max(1e-7, 1e-5 * ref_g[name].abs().max().item())
        torch.testing.assert_close(
            got_g[name], ref_g[name], rtol=1e-4, atol=atol, msg=lambda m, n=name: f"{n}: {m}"
        )
    return ref_g


@pytest.fixture
def ids():
    torch.manual_seed(2)
    return torch.randint(0, VOCAB, (2, 24))


@pytest.mark.parametrize("pad_to", [1, 128])
def test_lora_lm_head_parity(ids, pad_to):
    pm = _peft(_tiny_model())
    head = _lm_head(pm)
    assert "default" in head.lora_A and head.lora_B["default"].weight.abs().sum() > 0
    grads = _compare(pm, ids, pad_to=pad_to)
    # grads reach lm_head A/B, embed LoRA and layer LoRA (through hidden)
    assert any("lm_head.lora_A" in n for n in grads)
    assert any("lm_head.lora_B" in n for n in grads)
    assert any("embed_tokens.lora_embedding" in n for n in grads)
    assert any("layers.0.self_attn.q_proj.lora_A" in n for n in grads)


def test_lora_delta_is_not_dropped(ids):
    """Guard against the verl bug: base-weight-only logits must differ."""
    from verl.utils.experimental.torch_functional import FusedLinearForPPO

    pm = _peft(_tiny_model())
    labels = torch.roll(ids, -1, -1)
    with torch.no_grad():
        h = _hidden(pm, ids)
        base_lp, _ = FusedLinearForPPO()(h, _lm_head(pm).weight, labels, 1.0)
        ours, _ = flp.fused_lm_head_logprobs(_lm_head(pm), h, labels, 1.0, "torch")
        ref, _ = _reference(pm, ids, labels, 1.0)
    torch.testing.assert_close(ours, ref, atol=1e-5, rtol=0)
    assert (base_lp - ref).abs().max() > 1e-2


def test_hidden_grad_parity(ids):
    pm = _peft(_tiny_model())
    labels = torch.roll(ids, -1, -1)
    head = _lm_head(pm)
    h0 = _hidden(pm, ids).detach()
    h_ref = h0.clone().requires_grad_()
    logits = head(h_ref).float()
    ref = (logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)).sum()
    ref.backward()
    h_f = h0.clone().requires_grad_()
    lp, _ = flp.fused_lm_head_logprobs(head, h_f, labels, 1.0, "torch")
    lp.sum().backward()
    torch.testing.assert_close(h_f.grad, h_ref.grad, rtol=1e-4, atol=1e-6)


def test_disabled_adapter_matches_base(ids):
    """verl computes ref log-probs with ``disable_adapter()`` on the actor."""
    pm = _peft(_tiny_model())
    labels = torch.roll(ids, -1, -1)
    with torch.no_grad(), pm.disable_adapter():
        ref, ref_ent = _reference(pm, ids, labels, 1.0)
        lp, ent = _fused(pm, ids, labels, 1.0)
    torch.testing.assert_close(lp, ref, atol=1e-5, rtol=0)
    torch.testing.assert_close(ent, ref_ent, atol=1e-5, rtol=0)


def test_tied_embeddings(ids):
    pm = _peft(_tiny_model(tie=True))
    _compare(pm, ids)


def test_modules_to_save_lm_head(ids):
    pm = _peft(_tiny_model(), modules_to_save=["lm_head"], exclude_head=True, tie_guard=False)
    from peft.utils.other import ModulesToSaveWrapper

    assert isinstance(_lm_head(pm), ModulesToSaveWrapper)
    grads = _compare(pm, ids)
    assert any("lm_head.modules_to_save" in n for n in grads)


def test_dropout_train_mode(ids):
    pm = _peft(_tiny_model(), dropout=0.3)
    pm.train()
    _compare(pm, ids, seed=123)


def test_dora_falls_back(ids):
    pm = _peft(_tiny_model(), use_dora=True)
    flp._WARNED.clear()
    with pytest.warns(UserWarning, match="not exactly decomposable"):
        _compare(pm, ids)


def test_install_is_opt_in(monkeypatch):
    monkeypatch.delenv(flp.ENV_FLAG, raising=False)
    assert flp.enabled() is False
    assert flp.install_fused_lora_logprobs() is False
    monkeypatch.setenv(flp.ENV_BACKEND, "bogus")
    with pytest.raises(ValueError):
        flp.backend()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA + triton")
def test_triton_bf16_parity():
    """bf16 fused triton vs bf16 materialized logits, both scored against an fp32 head.

    Same bf16 hidden states for all three; the fused path must be at least as close to
    the fp32 truth as the materialized path (it skips the bf16 rounding of the logits).
    """
    pytest.importorskip("verl.utils.kernel.linear_cross_entropy")
    torch.manual_seed(3)
    ids = torch.randint(0, VOCAB, (1, 512), device="cuda")
    labels = torch.roll(ids, -1, -1)
    pm = _peft(_tiny_model()).cuda().to(torch.bfloat16)
    pm32 = _peft(_tiny_model()).cuda()
    pm32.load_state_dict({k: v.float() for k, v in pm.state_dict().items()})
    with torch.no_grad():
        h0 = _hidden(pm, ids)
    temp = 0.7

    def ref_logp(head, h):
        logits = head(h).float() / temp
        lp = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        ent = torch.logsumexp(logits, -1) - (logits.softmax(-1) * logits).sum(-1)
        return lp, ent

    def run(model, h, fused):
        model.zero_grad(set_to_none=True)
        h = h.clone().requires_grad_()
        if fused:
            lp, ent = flp.fused_lm_head_logprobs(_lm_head(model), h, labels, temp, "triton")
            assert lp.dtype == torch.float32
        else:
            lp, ent = ref_logp(_lm_head(model), h)
        _loss(lp, ent).backward()
        head = _lm_head(model)
        grads = [h.grad, head.lora_A["default"].weight.grad, head.lora_B["default"].weight.grad]
        return lp.detach(), ent.detach(), [g.float().flatten() for g in grads]

    truth = run(pm32, h0.float(), fused=False)
    mat = run(pm, h0, fused=False)
    fus = run(pm, h0, fused=True)

    def err(x):
        return (x[0] - truth[0]).abs().max().item(), (x[1] - truth[1]).abs().max().item()

    (mat_lp, mat_ent), (fus_lp, fus_ent) = err(mat), err(fus)
    assert fus_lp <= 1.25 * mat_lp + 1e-3, (fus_lp, mat_lp)
    assert fus_ent <= 1.25 * mat_ent + 1e-3, (fus_ent, mat_ent)
    for i, name in enumerate(("hidden", "lora_A", "lora_B")):
        cos_f = torch.nn.functional.cosine_similarity(fus[2][i], truth[2][i], dim=0).item()
        cos_m = torch.nn.functional.cosine_similarity(mat[2][i], truth[2][i], dim=0).item()
        assert cos_f > 0.999 and cos_f >= cos_m - 1e-3, (name, cos_f, cos_m)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA + triton + flash-attn")
def test_dp_actor_rmpad_parity(tmp_path):
    """Production actor path, not just the head: verl ``DataParallelPPOActor._forward_micro_batch``
    with remove-padding + ``use_fused_kernels`` (triton) + gradient checkpointing + autocast on a
    left-padded prompt / right-padded response batch, ref pass via ``disable_adapter``.

    Scored against an independent fp32 reference (unpadded per-sequence forward, response
    log-probs sliced by hand), so a token misalignment, a temperature applied twice / never,
    a wrong ref pass, or mis-scaled LoRA grads fail here. The fused path must be at least as
    close to the reference as verl's materialized-logits path.
    """
    pytest.importorskip("flash_attn")
    pytest.importorskip("verl.utils.kernel.linear_cross_entropy")
    dp_actor = pytest.importorskip("verl.workers.actor.dp_actor")
    import torch.distributed as dist
    from omegaconf import OmegaConf
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from verl.models.transformers.monkey_patch import apply_monkey_patch
    from verl.trainer.ppo.core_algos import kl_penalty

    temp = 0.7
    cfg = Qwen3Config(
        vocab_size=2048,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    created = not dist.is_initialized()
    if created:
        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/pg", rank=0, world_size=1)
    orig_forward = Qwen3ForCausalLM.forward
    try:
        torch.manual_seed(0)
        base = Qwen3ForCausalLM._from_config(cfg, attn_implementation="flash_attention_2")
        apply_monkey_patch(model=base, use_remove_padding=True, use_fused_kernels=False)
        base32 = Qwen3ForCausalLM._from_config(cfg, attn_implementation="eager")
        base32.load_state_dict(base.state_dict())
        pm = _peft(base.to(torch.bfloat16)).cuda().to(torch.bfloat16)
        pm.base_model.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        pm.base_model.model.enable_input_require_grads()
        pm.train()
        pm32 = _peft(base32).cuda()
        pm32.load_state_dict({k: v.float() for k, v in pm.state_dict().items()})

        # left-padded prompts (P=16), right-padded responses (R=24), varied lengths
        P, R, bs = 16, 24, 4
        g = torch.Generator().manual_seed(4)
        ids = torch.randint(1, cfg.vocab_size, (bs, P + R), generator=g)
        mask = torch.ones(bs, P + R, dtype=torch.long)
        for b, (pp, rr) in enumerate([(0, 0), (5, 3), (11, 10), (2, 17)]):
            mask[b, :pp] = 0
            mask[b, P + R - rr :] = 0
        ids = ids * mask
        batch = {
            "input_ids": ids,
            "attention_mask": mask,
            "position_ids": (mask.cumsum(-1) - 1).clamp(min=0),
            "responses": ids[:, P:],
            "response_mask": mask[:, P:],
        }
        batch = {k: v.cuda() for k, v in batch.items()}
        rmask = batch["response_mask"].bool()
        w = torch.linspace(0.5, 1.5, bs * R, device="cuda").view(bs, R)

        def loss_of(lp, ref, ent):
            m = rmask.float()
            kl = kl_penalty(logprob=lp, ref_logprob=ref, kl_penalty="low_var_kl")
            return ((w * lp + 0.3 * kl + 0.1 * w.flip(-1) * ent) * m).sum() / m.sum()

        # independent fp32 reference: each sequence unpadded, logits[t] scores token t+1
        def ref_forward(model):
            lp = torch.zeros(bs, R, device="cuda")
            ent = torch.zeros(bs, R, device="cuda")
            for b in range(bs):
                valid = batch["attention_mask"][b].bool()
                seq = batch["input_ids"][b][valid][None]
                logits = model(input_ids=seq).logits.float()[0] / temp
                n_resp = int(rmask[b].sum())
                lg = logits[-n_resp - 1 : -1]
                tgt = seq[0, -n_resp:]
                lp[b, :n_resp] = lg.log_softmax(-1).gather(-1, tgt[:, None])[:, 0]
                ent[b, :n_resp] = torch.logsumexp(lg, -1) - (lg.softmax(-1) * lg).sum(-1)
            return lp, ent

        with torch.no_grad(), pm32.disable_adapter():
            ref32, _ = ref_forward(pm32)
        lp32, ent32 = ref_forward(pm32)
        loss_of(lp32, ref32, ent32).backward()
        truth = {
            n: p.grad.float().flatten() for n, p in pm32.named_parameters() if p.grad is not None
        }

        acfg = OmegaConf.create(
            dict(
                use_remove_padding=True,
                use_fused_kernels=False,
                ulysses_sequence_parallel_size=1,
                use_dynamic_bsz=False,
                use_prefix_grouper=False,
                entropy_from_logits_with_chunking=False,
                use_torch_compile=False,
                fsdp_config=dict(dtype="bfloat16"),
                entropy_checkpointing=False,
                calculate_sum_pi_squared=False,
            )
        )
        actor = dp_actor.DataParallelPPOActor(acfg, pm, actor_optimizer=None)

        def run(fused):
            Qwen3ForCausalLM.forward = flp._make_forward("triton") if fused else orig_forward
            actor.use_fused_kernels = fused
            pm.zero_grad(set_to_none=True)
            with torch.no_grad(), pm.disable_adapter():
                ref = actor._forward_micro_batch(batch, temperature=temp)["log_probs"].float()
            out = actor._forward_micro_batch(batch, temperature=temp, calculate_entropy=True)
            lp, ent = out["log_probs"].float(), out["entropys"].float()
            loss_of(lp, ref, ent).backward()
            grads = {
                n: p.grad.float().flatten() for n, p in pm.named_parameters() if p.grad is not None
            }
            return ref.detach(), lp.detach(), ent.detach(), grads

        results = {"fused": run(True), "materialized": run(False)}
        errs = {}
        for name, (ref, lp, ent, grads) in results.items():
            assert set(grads) == set(truth)
            errs[name] = [
                (x - t)[rmask].abs().max().item()
                for x, t in ((ref, ref32), (lp, lp32), (ent, ent32))
            ]
            # (PEFT inits the embedding LoRA's A to 0, so its B grad is exactly 0 everywhere)
            assert all(grads[n].norm() == 0 for n in truth if truth[n].norm() == 0)
            errs[name].append(
                min(
                    torch.nn.functional.cosine_similarity(grads[n], truth[n], dim=0).item()
                    for n in truth
                    if truth[n].norm() > 0
                )
            )
        fus, mat = errs["fused"], errs["materialized"]
        # bf16 trunk -> absolute errors are ~1e-2; a misalignment gives O(1) errors.
        for i, what in enumerate(("ref_lp", "lp", "entropy")):
            assert fus[i] < 0.1 and fus[i] <= 1.25 * mat[i] + 1e-3, (what, fus[i], mat[i])
        assert fus[3] > 0.99 and fus[3] >= mat[3] - 1e-3, ("min grad cosine", fus[3], mat[3])
    finally:
        Qwen3ForCausalLM.forward = orig_forward
        if created:
            dist.destroy_process_group()
