"""Equality / training-safety / benchmark harness for patches/lora_fast_collect.py.

Run by tests/test_lora_fast_collect.py (gloo). Manually:
python tests/lora_fast_collect_harness.py --backend gloo [--model qwen3|qwen35moe|gemma4moe|gemma4dense]
python tests/lora_fast_collect_harness.py --backend nccl [--model ...]   # GPU, verl + grpo patch stack
python tests/lora_fast_collect_harness.py --backend nccl --bench         # Qwen3-shaped hidden 4096 x 8 layers

Without an importable verl (host), the needed functions (wrap policy, collect_lora_params,
layered_summon_lora_params, ParamWrapper parent-FSDP marking) are exec'd verbatim from the
vendored ``.deps/verl/verl/utils/fsdp_utils.py``; the only edit is ``.cpu()`` ->
``.cpu().clone()`` because on CPU ``.cpu()`` is a no-op view into summoned storage that
FSDP frees when the summon exits.
"""

from __future__ import annotations

import argparse
import ast
import functools
import os
import re
import statistics
import sys
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_GRPO_SRC = os.path.join(_REPO, "src")
if _GRPO_SRC not in sys.path:
    sys.path.insert(0, _GRPO_SRC)

from torch.distributed.fsdp import FullyShardedDataParallel as FSDP  # noqa: E402
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy, StateDictType  # noqa: E402
from torch.distributed.fsdp.api import ShardedStateDictConfig  # noqa: E402

try:
    import verl.utils.fsdp_utils as vfu

    HAVE_VERL = True
except Exception:
    vfu = None
    HAVE_VERL = False

_VENDORED = (
    "fsdp_version",
    "get_fsdp_wrap_policy",
    "collect_lora_params",
    "layered_summon_lora_params",
    "mark_lora_parameter_factors_for_parent_fsdp",
    "_fsdp_safe_lora_parameter_forward",
)


def _load_vendored_verl():
    cands = [
        os.path.join(_REPO, ".deps/verl/verl/utils/fsdp_utils.py"),
        str(Path(__file__).resolve().parents[1] / ".deps/verl/verl/utils/fsdp_utils.py"),
    ]
    path = next(p for p in cands if os.path.exists(p))
    tree = ast.parse(open(path).read())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in _VENDORED]
    code = ast.unparse(ast.Module(body=nodes, type_ignores=[])).replace(".cpu()", ".cpu().clone()")
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.fsdp.wrap import (
        size_based_auto_wrap_policy,
        transformer_auto_wrap_policy,
    )
    from transformers.trainer_pt_utils import get_module_class_from_name

    ns = dict(
        torch=torch,
        nn=nn,
        re=re,
        dist=dist,
        functools=functools,
        OrderedDict=OrderedDict,
        FSDP=FSDP,
        FSDPModule=FSDPModule,
        size_based_auto_wrap_policy=size_based_auto_wrap_policy,
        transformer_auto_wrap_policy=transformer_auto_wrap_policy,
        get_module_class_from_name=get_module_class_from_name,
        get_torch_device=lambda: torch.cuda,
        get_device_name=lambda: "cpu",
    )
    exec(compile(code, path, "exec"), ns)
    missing = set(_VENDORED) - set(ns)
    assert not missing, missing
    return SimpleNamespace(**{k: ns[k] for k in _VENDORED})


if not HAVE_VERL:
    vfu = _load_vendored_verl()


def _unwrapped(fn):
    while getattr(fn, "_grpo_lora_fast", False) or getattr(fn, "_grpo_no_embed", False):
        fn = fn.__wrapped__
    return fn


def stock_collect(module, layered=False):
    """verl's stock collect (unwrapped from grpo wrappers) with save_embedding_layers=False."""
    from grpo_library.patches import lora_fast_collect as lg

    with lg._no_embedding_layers():
        return _unwrapped(vfu.collect_lora_params)(
            module=module, layered_summon=layered, base_sync_done=True
        )


# ---- models ------------------------------------------------------------------------------
def _cfg_qwen3(bench):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    if bench:
        cfg = Qwen3Config(
            vocab_size=151936,
            hidden_size=4096,
            intermediate_size=12288,
            num_hidden_layers=8,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            tie_word_embeddings=False,
        )
    else:  # odd sizes so LoRA params straddle shard boundaries
        cfg = Qwen3Config(
            vocab_size=1031,
            hidden_size=96,
            intermediate_size=200,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=24,
            tie_word_embeddings=False,
        )
    return Qwen3ForCausalLM(cfg), cfg.vocab_size


def _cfg_qwen35moe(bench):
    from transformers import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

    text = dict(
        vocab_size=1031,
        hidden_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=24,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=40,
        shared_expert_intermediate_size=40,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        tie_word_embeddings=False,
    )
    vision = dict(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        out_hidden_size=96,
        num_position_embeddings=16,
    )
    cfg = Qwen3_5MoeConfig(text_config=text, vision_config=vision, tie_word_embeddings=False)
    return Qwen3_5MoeForConditionalGeneration(cfg), cfg.text_config.vocab_size


def _cfg_gemma4moe(bench):
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration

    text = dict(
        vocab_size=1031,
        hidden_size=96,
        intermediate_size=200,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=24,
        global_head_dim=48,
        sliding_window=16,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        vocab_size_per_layer_input=1031,
        hidden_size_per_layer_input=8,
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=40,
        tie_word_embeddings=False,
    )
    cfg = Gemma4Config(text_config=text, tie_word_embeddings=False)
    return Gemma4ForConditionalGeneration(cfg), cfg.text_config.vocab_size


def _cfg_gemma4dense(bench):
    """E4B-shaped: dense, per-layer inputs, tied embeddings, KV-shared tail layers."""
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration

    text = dict(
        vocab_size=1031,
        hidden_size=96,
        intermediate_size=200,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=24,
        global_head_dim=48,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        vocab_size_per_layer_input=1031,
        hidden_size_per_layer_input=8,
        enable_moe_block=False,
        num_kv_shared_layers=2,
        tie_word_embeddings=True,
    )
    cfg = Gemma4Config(text_config=text, tie_word_embeddings=True)
    return Gemma4ForConditionalGeneration(cfg), cfg.text_config.vocab_size


MODELS = {
    "qwen3": _cfg_qwen3,
    "qwen35moe": _cfg_qwen35moe,
    "gemma4moe": _cfg_gemma4moe,
    "gemma4dense": _cfg_gemma4dense,
}


def _collect_globals():
    """Namespace verl's collect_lora_params resolves layered_summon_lora_params from."""
    return _unwrapped(vfu.collect_lora_params).__globals__


def _set_layered(fn):
    g = _collect_globals()
    prev = g["layered_summon_lora_params"]
    g["layered_summon_lora_params"] = fn
    if not isinstance(vfu, SimpleNamespace):
        return prev
    vfu.layered_summon_lora_params = fn
    return prev


def _verl_targets(model, expert_rank=4, shared_expert_rank=4, r=8, alpha=16):
    """fsdp_workers target resolution for target_modules=all-linear-and-embedding (+ rank_pattern)."""
    target_modules = [
        n for n, m in model.named_modules() if n and isinstance(m, (nn.Linear, nn.Embedding))
    ]
    packed = []
    for mn, m in model.named_modules():
        cls = type(m).__name__.lower()
        if "expert" not in cls and "router" not in cls:
            continue
        for pn, p in m.named_parameters(recurse=False):
            if p.ndim in (2, 3):
                packed.append(f"{mn}.{pn}")
    rank_pattern = {}
    if packed:
        rank_pattern.update(
            {
                "experts.gate_up_proj": expert_rank,
                "experts.down_proj": expert_rank,
                "gate": expert_rank,
                "shared_expert_gate": expert_rank,
            }
        )
        rank_pattern.update(
            {
                k: shared_expert_rank
                for k in (
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                    "shared_expert.gate_proj",
                    "shared_expert.up_proj",
                    "shared_expert.down_proj",
                    "shared_expert.gate_up_proj",
                    "shared_expert_gate",
                )
            }
        )
    kw = dict(
        r=r,
        lora_alpha=alpha,
        target_modules=target_modules,
        target_parameters=sorted(set(packed)) or None,
        lora_dropout=0.0,
        bias="none",
    )
    if rank_pattern:
        kw["rank_pattern"] = rank_pattern
        kw["alpha_pattern"] = {k: int(v * alpha / r) for k, v in rank_pattern.items()}
    return kw, len(packed)


def build(rank, device, bench, model_name, seed=0):
    from peft import LoraConfig, TaskType, get_peft_model

    torch.manual_seed(seed)
    with torch.device("cpu"):
        model, vocab = MODELS[model_name](bench)
    model.to(torch.bfloat16)
    kw, n_packed = _verl_targets(model, r=32 if bench else 8, alpha=64 if bench else 16)
    model = get_peft_model(
        model, LoraConfig(task_type=TaskType.CAUSAL_LM, **kw), autocast_adapter_dtype=False
    )
    torch.manual_seed(seed + 1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n or "lora_embedding_" in n:  # B / embed A are zero-init in PEFT
                p.normal_(0, 0.02)
    marked = vfu.mark_lora_parameter_factors_for_parent_fsdp(model)
    model.to(torch.bfloat16)
    from torch.distributed.device_mesh import init_device_mesh

    # device_mesh as verl passes it: SHARDED_STATE_DICT then yields DTensors (stock calls full_tensor())
    kw = {
        "device_id": torch.device("cpu"),
        "device_mesh": init_device_mesh("cpu", (dist.get_world_size(),)),
    }
    if device.type == "cuda":
        kw = dict(
            device_id=device,
            device_mesh=init_device_mesh("cuda", (dist.get_world_size(),)),
            mixed_precision=MixedPrecision(torch.bfloat16, torch.float32, torch.float32),
        )
    fsdp = FSDP(
        model,
        auto_wrap_policy=vfu.get_fsdp_wrap_policy(module=model, config=None, is_lora=True),
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        sync_module_states=device.type == "cuda",
        use_orig_params=True,
        **kw,
    )
    FSDP.set_state_dict_type(
        fsdp, StateDictType.SHARDED_STATE_DICT, ShardedStateDictConfig()
    )  # as verl
    return fsdp, vocab, n_packed, marked


def describe_units(fsdp):
    rows = []
    names_of = {id(m): n for n, m in fsdp.named_modules(remove_duplicate=False)}
    for u in FSDP.fsdp_modules(fsdp):
        fp = u._handle.flat_param if u._handle else None
        if fp is None:
            continue
        names = [pn for pn, _, _ in fp._param_infos]
        lora = [pn for (pn, m, _) in fp._param_infos if "lora_" in f"{names_of[id(m)]}.{pn}"]
        rows.append(
            (
                type(u._fsdp_wrapped_module).__name__,
                fp._unpadded_unsharded_size.numel(),
                len(names),
                len(lora),
            )
        )
    return rows


def stock_collect_preserve(module):
    """verl stock with preserve_tensor_device=True (fast CUDA-IPC sync): layered, device clones."""
    from grpo_library.patches import lora_fast_collect as lg

    with lg._no_embedding_layers():
        return _unwrapped(vfu.collect_lora_params)(
            module=module, layered_summon=False, base_sync_done=True, preserve_tensor_device=True
        )


def compare(ref, fast, tag, rank, strict_order=False, device_type="cpu"):
    order_ok = list(ref) == list(fast)
    bad = [
        k
        for k in ref
        if k in fast
        and not (
            ref[k].dtype == fast[k].dtype
            and ref[k].shape == fast[k].shape
            and torch.equal(ref[k], fast[k])
        )
    ]
    dev_ok = all(t.device.type == device_type for t in fast.values())
    ok = set(ref) == set(fast) and not bad and dev_ok and (order_ok or not strict_order)
    t = torch.tensor([int(ok)], device="cuda" if dist.get_backend() == "nccl" else "cpu")
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    if rank == 0:
        print(
            f"[{tag}] keys ref={len(ref)} fast={len(fast)} same_set={set(ref) == set(fast)} same_order={order_ok} "
            f"mismatched={len(bad)} all_{device_type}={dev_ok} -> {'PASS' if t.item() else 'FAIL'}"
            + (
                f" bad={bad[:3]} only_ref={sorted(set(ref) - set(fast))[:3]} only_fast={sorted(set(fast) - set(ref))[:3]}"
                if not t.item()
                else ""
            ),
            flush=True,
        )
    return bool(t.item())


def sharded_state_ok(fsdp):
    return all(
        u._handle.flat_param.size() == u._handle.flat_param._sharded_size
        for u in FSDP.fsdp_modules(fsdp)
        if u._handle
    )


def fwd_bwd(fsdp, vocab, device, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (2, 32), generator=g).to(device)
    out = fsdp(input_ids=ids, labels=ids, use_cache=False)
    out.loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in fsdp.named_parameters() if p.grad is not None}
    return out.loss.detach().clone(), grads


def _reset_state(lg):
    lg._STATE.update(
        disabled=False,
        calls=0,
        logged=False,
        disabled_layered=False,
        layered_calls=0,
        layered_keys={},
        logged_layered=False,
        disabled_preserve=False,
        preserve_calls=0,
        logged_preserve=False,
    )


def run_checks(fsdp, vocab, device, rank, lg, model_name):
    ok = True
    # --- full (layered_summon=False) path
    ref = stock_collect(fsdp)
    fast = lg.collect_lora_params_fast(fsdp)
    ok &= compare(ref, fast, "full/init", rank)
    init_fast = {k: v.clone() for k, v in fast.items()}
    ok &= bool(sharded_state_ok(fsdp))

    # --- root cause + fix: raw verl layered stock drops root-owned embedding LoRA (Gemma4
    # embed_tokens_per_layer); layered_lora_complete appends it (PEFT names, full-model values).
    from grpo_library.patches import layered_lora_complete as llc

    raw_fn = _collect_globals()["layered_summon_lora_params"]
    raw_fn = getattr(raw_fn, llc._INNER, raw_fn)
    _set_layered(raw_fn)
    bug = stock_collect(fsdp, layered=True)
    pl_ref = [k for k in ref if "embed_tokens_per_layer" in k]
    dropped = sorted(set(ref) - set(bug))
    _set_layered(llc.wrap_layered_summon(raw_fn))
    fixed = stock_collect(fsdp, layered=True)
    exp_pl = 2 if model_name.startswith("gemma4") else 0
    fix_ok = (
        len(pl_ref) == exp_pl
        and set(fixed) == set(ref)
        and list(fixed)[: len(bug)] == list(bug)
        and all(torch.equal(fixed[k], bug[k]) for k in bug)
        and all(fixed[k].dtype == ref[k].dtype and torch.equal(fixed[k], ref[k]) for k in ref)
        and all(v.device.type == "cpu" for v in fixed.values())
    )
    t = torch.tensor([int(fix_ok)], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    if rank == 0:
        print(
            f"[layered/root-cause] raw stock drops {dropped} (expected per-layer keys {pl_ref})",
            flush=True,
        )
        print(
            f"[layered/completed] keys raw={len(bug)} completed={len(fixed)} full={len(ref)} "
            f"per_layer_keys={[k for k in fixed if 'embed_tokens_per_layer' in k]} "
            f"prefix_order_kept={list(fixed)[: len(bug)] == list(bug)} -> {'PASS' if t.item() else 'FAIL'}",
            flush=True,
        )
    ok &= bool(t.item())
    ok &= compare(ref, fixed, "layered/completed-vs-full", rank)
    ok &= set(dropped) == set(pl_ref)
    # lora_fast_collect layered mode on RAW stock: appends what stock omitted (belt and braces)
    _set_layered(raw_fn)
    _reset_state(lg)
    wrap_raw = lg._make_wrapper(_unwrapped(vfu.collect_lora_params))
    r1 = wrap_raw(module=fsdp, layered_summon=True, base_sync_done=True)
    r2 = wrap_raw(module=fsdp, layered_summon=True, base_sync_done=True)
    ok &= compare(
        fixed, r1, "layered/fast-collect-on-raw-stock(validating)", rank, strict_order=True
    )
    ok &= compare(fixed, r2, "layered/fast-collect-on-raw-stock(fast)", rank, strict_order=True)
    _set_layered(llc.wrap_layered_summon(raw_fn))

    # --- layered_summon=True path via the wrapper (1st call validates + learns keys, 2nd is fast)
    _reset_state(lg)
    wrap = lg._make_wrapper(_unwrapped(vfu.collect_lora_params))
    ref_l = stock_collect(fsdp, layered=True)
    v1 = wrap(module=fsdp, layered_summon=True, base_sync_done=True)
    v2 = wrap(module=fsdp, layered_summon=True, base_sync_done=True)
    ok &= compare(ref_l, v1, "layered/validating-call", rank, strict_order=True)
    ok &= compare(ref_l, v2, "layered/fast-call", rank, strict_order=True)
    ok &= lg._STATE["layered_calls"] == 2 and not lg._STATE["disabled_layered"]
    if rank == 0:
        print(
            f"  layered vs full keys: only_layered={sorted(set(ref_l) - set(ref))[:4]} "
            f"only_full={sorted(set(ref) - set(ref_l))[:4]} ({len(ref_l)} vs {len(ref)})",
            flush=True,
        )
        kinds = {
            "expert": sum("expert" in k for k in ref_l),
            "embed/head": sum(("embed" in k or "lm_head" in k) for k in ref_l),
        }
        print(
            f"  layered key kinds: {kinds}; sample expert keys: {[k for k in ref_l if 'experts' in k][:3]}",
            flush=True,
        )

    # --- preserve_tensor_device=True (fast CUDA-IPC sync): stock ignores layered_summon and runs
    # layered_summon_lora_params(preserve_tensor_device=True); the wrapper validates against it on
    # the first call, then returns device tensors (views into one gathered buffer), either flag.
    ref_p = stock_collect_preserve(fsdp)
    p1 = wrap(module=fsdp, layered_summon=False, base_sync_done=True, preserve_tensor_device=True)
    p2 = wrap(module=fsdp, layered_summon=True, base_sync_done=True, preserve_tensor_device=True)
    ok &= compare(
        ref_p, p1, "preserve/validating-call", rank, strict_order=True, device_type=device.type
    )
    ok &= compare(ref_p, p2, "preserve/fast-call", rank, strict_order=True, device_type=device.type)
    one_buf = len({t.untyped_storage().data_ptr() for t in p2.values()}) == 1
    ok &= one_buf and lg._STATE["preserve_calls"] == 2 and not lg._STATE["disabled_preserve"]
    ok &= lg._STATE["layered_calls"] == 2  # preserve has its own counter / key list
    if rank == 0:
        print(
            f"[preserve] {len(p2)} tensors on {device.type}, one buffer={one_buf}, "
            f"preserve_calls={lg._STATE['preserve_calls']}",
            flush=True,
        )
    del p1, p2

    # --- optimizer step, compare both paths again
    opt = torch.optim.AdamW([p for p in fsdp.parameters() if p.requires_grad], lr=1e-2)
    fwd_bwd(fsdp, vocab, device, 10)
    opt.step()
    opt.zero_grad(set_to_none=True)
    ref = stock_collect(fsdp)
    fast = lg.collect_lora_params_fast(fsdp)
    changed = sum(not torch.equal(init_fast[k], fast[k]) for k in fast)
    if rank == 0:
        print(f"  tensors changed by opt step: {changed}/{len(fast)}", flush=True)
    # dense: every factor gets a gradient; MoE/VL: vision + unrouted-expert factors see none from text-only input
    need = len(fast) if model_name == "qwen3" else 1
    ok &= compare(ref, fast, "full/after-opt-step", rank) and changed >= need
    ref_l = stock_collect(fsdp, layered=True)
    ok &= compare(
        ref_l,
        wrap(module=fsdp, layered_summon=True, base_sync_done=True),
        "layered/after-opt-step",
        rank,
        strict_order=True,
    )
    ok &= compare(
        stock_collect_preserve(fsdp),
        wrap(module=fsdp, layered_summon=True, base_sync_done=True, preserve_tensor_device=True),
        "preserve/after-opt-step",
        rank,
        strict_order=True,
        device_type=device.type,
    )

    # --- training after collect: stock-layered -> fwd/bwd vs fast-layered -> fwd/bwd, same inputs
    stock_collect(fsdp, layered=True)
    l1, g1 = fwd_bwd(fsdp, vocab, device, 20)
    opt.zero_grad(set_to_none=True)
    wrap(module=fsdp, layered_summon=True, base_sync_done=True)
    ok_shard = sharded_state_ok(fsdp)
    l2, g2 = fwd_bwd(fsdp, vocab, device, 20)
    opt.zero_grad(set_to_none=True)
    gok = set(g1) == set(g2) and all(torch.equal(g1[k], g2[k]) for k in g1) and torch.equal(l1, l2)
    t = torch.tensor([int(gok and ok_shard)], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    if rank == 0:
        print(
            f"[train-after-collect] loss {l1.item():.6f} vs {l2.item():.6f}, {len(g1)} local grads "
            f"exactly equal & sharded state -> {'PASS' if t.item() else 'FAIL'}",
            flush=True,
        )
    ok &= bool(t.item())
    opt.step()
    opt.zero_grad(set_to_none=True)

    if not HAVE_VERL:
        ok &= compare(
            stock_collect(fsdp), lg.collect_lora_params_fast(fsdp), "full/after-2nd-step", rank
        )
        ok &= compare(
            stock_collect(fsdp, layered=True),
            wrap(module=fsdp, layered_summon=True, base_sync_done=True),
            "layered/after-2nd-step",
            rank,
            strict_order=True,
        )
        return ok

    # --- installed production stack: bucketed_summon + lora_payload + lora_fast_collect
    import verl.workers.fsdp_workers as fw

    from grpo_library.patches import bucketed_summon as bs
    from grpo_library.patches.lora_payload import install_lora_payload_filter

    raw_layered = vfu.layered_summon_lora_params  # completed verl stock (set above)
    assert getattr(raw_layered, "_grpo_layered_complete", False)
    bs.apply_bucketed_summon_patch()
    assert getattr(vfu.layered_summon_lora_params, "_grpo_layered_complete", False)
    assert (
        getattr(
            getattr(vfu.layered_summon_lora_params, "_grpo_layered_complete_inner", None),
            "_grpo_bucketed",
            False,
        )
        or not bs._enabled()
    )
    install_lora_payload_filter()
    lg.install_lora_fast_collect()
    lg.install_lora_fast_collect()  # idempotent
    _reset_state(lg)
    assert getattr(vfu.collect_lora_params, "_grpo_lora_fast", False)
    assert fw.collect_lora_params is vfu.collect_lora_params
    assert getattr(vfu.layered_summon_lora_params, "_grpo_bucketed", False) or not bs._enabled()
    ref = stock_collect(fsdp)
    ok &= compare(
        ref,
        fw.collect_lora_params(module=fsdp, layered_summon=False, base_sync_done=True),
        "installed/full(validating)",
        rank,
    )
    ok &= compare(
        ref,
        fw.collect_lora_params(module=fsdp, layered_summon=False, base_sync_done=True),
        "installed/full(fast)",
        rank,
    )
    from grpo_library.patches import lora_fast_collect as _lg  # noqa: F401

    with lg._no_embedding_layers():
        raw = raw_layered(fsdp, preserve_tensor_device=False)  # un-bucketed (completed) verl stock
    ok &= compare(ref, raw, "installed/completed-stock-vs-full", rank)
    v1 = fw.collect_lora_params(
        module=fsdp, layered_summon=True, base_sync_done=True
    )  # validates vs bucketed
    v2 = fw.collect_lora_params(module=fsdp, layered_summon=True, base_sync_done=True)
    ok &= compare(raw, v1, "installed/layered(validating, vs raw stock)", rank, strict_order=True)
    ok &= compare(raw, v2, "installed/layered(fast, vs raw stock)", rank, strict_order=True)
    lay_dev = fw.collect_lora_params(
        module=fsdp, layered_summon=True, base_sync_done=True, preserve_tensor_device=True
    )
    dev_ok = set(lay_dev) >= {k for k in ref if "embed_tokens_per_layer" in k} and all(
        v.device.type == device.type for v in lay_dev.values()
    )
    if rank == 0:
        print(
            f"[fast-sync preserve_tensor_device] per-layer keys={[k for k in lay_dev if 'embed_tokens_per_layer' in k]}"
            f" -> {'PASS' if dev_ok else 'FAIL'}",
            flush=True,
        )
    ok &= dev_ok
    full = fw.collect_lora_params(module=fsdp, layered_summon=False, base_sync_done=False)
    if rank == 0:
        print(
            f"[delegation] preserve_tensor_device -> {len(lay_dev)} tensors on "
            f"{next(iter(lay_dev.values())).device.type}, base_sync_done=False -> {len(full)} base tensors, "
            f"state={ {k: v for k, v in lg._STATE.items() if k != 'layered_keys'} }",
            flush=True,
        )
    ok &= (
        not lg._STATE["disabled"]
        and not lg._STATE["disabled_layered"]
        and lg._STATE["layered_calls"] == 2
    )
    ok &= lg._STATE["preserve_calls"] == 1 and not lg._STATE["disabled_preserve"]
    lay_dev2 = fw.collect_lora_params(
        module=fsdp, layered_summon=True, base_sync_done=True, preserve_tensor_device=True
    )
    ok &= compare(
        lay_dev,
        lay_dev2,
        "installed/preserve(fast vs validating)",
        rank,
        strict_order=True,
        device_type=device.type,
    )
    if device.type == "cuda":
        ptr = next(iter(lay_dev2.values())).untyped_storage().data_ptr()
        seg = next(
            sg
            for sg in torch.cuda.memory_snapshot()
            if sg["address"] <= ptr < sg["address"] + sg["total_size"]
        )
        ne = not seg["is_expandable"]
        if rank == 0:
            print(
                f"[installed/preserve] gathered GPU buffer non-expandable (CUDA-IPC w/o SYS_PTRACE): {ne}",
                flush=True,
            )
        ok &= ne
    return ok


def worker(rank, world, backend, bench, model_name):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=os.environ.get("MASTER_PORT", "29533"))
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        device = torch.device("cpu")
    dist.init_process_group(backend, rank=rank, world_size=world)
    from grpo_library.patches import lora_fast_collect as lg

    fsdp, vocab, n_packed, marked = build(rank, device, bench, model_name)
    if rank == 0:
        rows = describe_units(fsdp)
        kinds = {}
        for kind, numel, n, nl in rows:
            k = kinds.setdefault((kind, nl > 0, n == nl), [0, 0])
            k[0] += 1
            k[1] += numel
        print(
            f"model={model_name} verl={'real' if HAVE_VERL else 'vendored-exec'} backend={backend} "
            f"FSDP units={len(rows)} packed_expert_targets={n_packed} parent_owned_factors={marked}",
            flush=True,
        )
        for (kind, has_lora, all_lora), (cnt, numel) in sorted(kinds.items()):
            print(
                f"  unit {kind:<28} count={cnt:<4} lora_params={'all' if all_lora else ('some' if has_lora else 'none')}"
                f" total_numel={numel}",
                flush=True,
            )

    if not bench:
        all_ok = run_checks(fsdp, vocab, device, rank, lg, model_name)
        if rank == 0:
            print(f"OVERALL {'PASS' if all_ok else 'FAIL'}", flush=True)
    else:

        def timed(fn, n=5):
            ts, mems = [], []
            fn()  # warmup
            for _ in range(n):
                torch.cuda.synchronize()
                dist.barrier()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                t0 = time.perf_counter()
                out = fn()
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
                mems.append((torch.cuda.max_memory_allocated() - base) / 2**20)
                del out
            return statistics.median(ts), max(mems)

        ref = stock_collect(fsdp)
        fast = lg.collect_lora_params_fast(fsdp)
        compare(ref, fast, "bench-equality", rank)
        nbytes = sum(t.numel() * t.element_size() for t in fast.values())
        del ref, fast
        ts, ms = timed(lambda: stock_collect(fsdp))
        tf, mf = timed(lambda: lg.collect_lora_params_fast(fsdp))
        tl, ml = timed(lambda: stock_collect(fsdp, layered=True))
        res = torch.tensor([ts, tf, ms, mf, tl, ml], device=device)
        dist.all_reduce(res, op=dist.ReduceOp.MAX)
        if rank == 0:
            total = sum(p.numel() for p in fsdp.parameters())  # sharded numel per rank
            print(
                f"[bench] payload={nbytes / 2**20:.1f} MiB  model_numel/rank={total / 1e6:.0f}M",
                flush=True,
            )
            print(
                f"[bench] stock        : median {res[0].item() * 1e3:.1f} ms, peak extra {res[2].item():.0f} MiB",
                flush=True,
            )
            print(
                f"[bench] stock layered: median {res[4].item() * 1e3:.1f} ms, peak extra {res[5].item():.0f} MiB",
                flush=True,
            )
            print(
                f"[bench] fast         : median {res[1].item() * 1e3:.1f} ms, peak extra {res[3].item():.0f} MiB  "
                f"speedup {res[0].item() / res[1].item():.1f}x",
                flush=True,
            )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="gloo")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--model", default="qwen3", choices=sorted(MODELS))
    a = ap.parse_args()
    mp.spawn(worker, args=(2, a.backend, a.bench, a.model), nprocs=2, join=True)
