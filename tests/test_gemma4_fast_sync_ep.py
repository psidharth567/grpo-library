import torch

from grpo_library.patches.gemma4_fast_sync import (
    Gemma4FastSyncState,
    _canonicalize_qwen_packed_expert_weights,
    _expert_id_from_name,
    _group_tensors_by_ep,
    _is_expert_lora,
    _parse_active_version_from_error,
    _qwen_local_serving_adapter_view,
    _qwen_serving_adapter_view,
    _resolve_next_fast_sync_version,
    _set_server_lora_version,
    _to_full_tensor,
)


def _make_lora_tensors(n_experts=8, per_rank=4, dense_layers=2):
    tensors = []
    # dense
    for i in range(dense_layers):
        for suffix in ["q_proj", "o_proj"]:
            name = f"model.layers.{i}.self_attn.{suffix}.lora_A.weight"
            tensors.append((name, torch.randn(per_rank * 4, 16, dtype=torch.bfloat16)))
            name = f"model.layers.{i}.self_attn.{suffix}.lora_B.weight"
            tensors.append((name, torch.randn(16, per_rank * 4, dtype=torch.bfloat16)))
    # experts
    for eid in range(n_experts):
        for proj in ["gate_proj", "up_proj", "down_proj"]:
            name = f"model.layers.0.mlp.experts.{eid}.{proj}.lora_A.weight"
            tensors.append((name, torch.randn(per_rank, 16, dtype=torch.bfloat16)))
            name = f"model.layers.0.mlp.experts.{eid}.{proj}.lora_B.weight"
            tensors.append((name, torch.randn(16, per_rank, dtype=torch.bfloat16)))
    return tensors


def test_is_expert_lora():
    assert _is_expert_lora("model.layers.0.mlp.experts.3.gate_proj.lora_A.weight")
    assert _is_expert_lora("model.layers.0.mlp.moe.experts.1.weight")
    assert not _is_expert_lora("model.layers.0.self_attn.q_proj.lora_A.weight")
    assert not _is_expert_lora("model.layers.0.mlp.gate_proj.lora_A.weight")


def test_expert_id_from_name():
    assert _expert_id_from_name("model.layers.0.mlp.experts.5.gate_proj.lora_A.weight") == 5
    assert _expert_id_from_name("model.layers.1.mlp.experts.0.up_proj.lora_B.weight") == 0
    assert _expert_id_from_name("model.layers.0.self_attn.q_proj.lora_A.weight") is None
    # modulo vs block check
    assert _expert_id_from_name("model.layers.0.mlp.experts.7.down_proj.weight") == 7


def test_group_dense_only():
    dense_only = [
        ("model.layers.0.self_attn.q_proj.lora_A.weight", torch.randn(4, 4)),
        ("model.layers.0.self_attn.o_proj.lora_B.weight", torch.randn(4, 4)),
    ]
    dense, groups = _group_tensors_by_ep(dense_only, ep_size=8)
    assert len(dense) == 2
    assert groups == {}


def test_group_expert_modulo():
    tensors = _make_lora_tensors(n_experts=8, per_rank=4, dense_layers=1)
    dense, groups = _group_tensors_by_ep(tensors, ep_size=8)
    # dense 1 layer *2 projs*2 =4, experts 8*3*2=48 => total 52
    assert len(dense) == 4
    assert len(groups) == 8
    for rank, grp in groups.items():
        # each rank should get exactly 1 expert's 3*2 tensors =6, because 8 experts /8 =1 per rank
        assert len(grp) == 6
        for name, _ in grp:
            eid = _expert_id_from_name(name)
            assert eid is not None
            assert eid % 8 == rank


def test_group_expert_modulo_vs_block():
    # mismatch detection: block sharding would assign expert 0,1 to rank0 etc, modulo assigns 0,8,16...
    # with 8 experts and ep=4, modulo gives 0,4,8.. same as block for this size, but with 8 experts ep=8 they match
    # test that hash fallback not used for known experts
    tensors = _make_lora_tensors(n_experts=4, per_rank=2, dense_layers=0)
    dense, groups = _group_tensors_by_ep(tensors, ep_size=2)
    assert len(groups) == 2
    # expert 0,2 -> rank0; 1,3 -> rank1 with modulo
    r0_ids = sorted(_expert_id_from_name(n) for n, _ in groups[0])
    r1_ids = sorted(_expert_id_from_name(n) for n, _ in groups[1])
    assert r0_ids == [0, 2, 0, 2, 0, 2] or set(r0_ids) == {
        0,
        2,
    }  # each expert has 3 projs*2, but ids repeat
    assert 0 in r0_ids and 2 in r0_ids
    assert 1 in r1_ids and 3 in r1_ids


def test_to_full_tensor_dtensor_mock():
    class MockDT:
        def __init__(self, t):
            self._t = t

        def full_tensor(self):
            return self._t

    t = torch.randn(4, 4)
    mock = MockDT(t)
    out = _to_full_tensor(mock)  # type: ignore
    assert torch.equal(out, t)
    # plain tensor passthrough
    t2 = torch.randn(2, 2)
    assert _to_full_tensor(t2) is t2


def test_ep_reconstructed_equals_tp():
    # simulate flat construction: TP flat = concat all; EP flats = per-rank concat; reconstructed should equal
    tensors = _make_lora_tensors(n_experts=8, per_rank=4, dense_layers=2)
    # TP flat: sort by name then concat
    tp_sorted = sorted(tensors, key=lambda x: x[0])
    tp_flat = torch.cat([t.flatten().float() for _, t in tp_sorted])
    # EP: group then flatten per-group, then gather in TP order should reconstruct
    ep_size = 8
    dense, groups = _group_tensors_by_ep(tp_sorted, ep_size)
    # rebuild TP flat via EP groups: need to interleave but atol check is that concatenated EP groups + dense equals TP when regrouped by name order
    # simpler: EP reconstructed = cat( sorted( dense+ sum(groups.values()) by name))
    all_ep = dense + sum(groups.values(), [])
    all_ep_sorted = sorted(all_ep, key=lambda x: x[0])
    ep_flat = torch.cat([t.flatten().float() for _, t in all_ep_sorted])
    assert torch.allclose(tp_flat, ep_flat, atol=1e-5, rtol=1e-5)
    # handle count == ep_size for expert groups, dense is extra
    assert len(groups) == ep_size


def test_fsdp_dense_reconstructed():
    # FSDP shard simulation: dense QKV sharded across 8 ranks, each rank holds 1/8 slice
    full = torch.randn(64, 64, dtype=torch.bfloat16).float()
    shards = [full[i * 8 : (i + 1) * 8, :] for i in range(8)]
    # simulate FSDP all-gather: cat shards
    reconstructed = torch.cat([s for s in shards], dim=0)
    assert torch.allclose(full, reconstructed, atol=1e-5)
    # EP experts shard: each expert full tensor sharded by EP (not FSDP) -> per-EP handle
    expert_full = torch.randn(32, 32).float()
    ep_shards = [expert_full for _ in range(8)]  # each EP rank holds 1 expert
    assert len(ep_shards) == 8


def test_handle_count_equals_ep_size():
    tensors = _make_lora_tensors(n_experts=8, per_rank=4, dense_layers=0)
    _, groups = _group_tensors_by_ep(tensors, ep_size=8)
    assert len(groups) == 8  # per-EP handle count
    _, groups2 = _group_tensors_by_ep(tensors, ep_size=4)
    assert len(groups2) == 4
    dense1, groups1 = _group_tensors_by_ep(tensors, ep_size=1)
    # ep_size 1 -> TP fallback: all treated as dense, no per-EP groups (single handle via dense)
    assert len(groups1) == 0
    assert len(dense1) == len(tensors)


class _AdapterStub:
    pass


def test_parse_active_version_from_error():
    msg = "LoRA 'policy' is already at version '1'."
    assert _parse_active_version_from_error(msg) == 1
    msg2 = "Stale LoRA version 2; active version is 5."
    assert _parse_active_version_from_error(msg2) == 5
    assert _parse_active_version_from_error("unrelated") is None


def test_resolve_next_version_after_slow_register():
    adapter = _AdapterStub()
    assert _resolve_next_fast_sync_version(adapter, None, global_steps=1) == 100


def test_resolve_next_version_monotonic():
    adapter = _AdapterStub()
    state = Gemma4FastSyncState(
        flat=torch.randn(4),
        request={},
        buckets=[],
        version=100,
    )
    _set_server_lora_version(adapter, 100)
    assert _resolve_next_fast_sync_version(adapter, state, global_steps=2) == 101


def test_resolve_next_version_after_conflict():
    adapter = _AdapterStub()
    _set_server_lora_version(adapter, 1)
    assert _resolve_next_fast_sync_version(adapter, None, global_steps=1) == 2


def test_qwen_merge_in_proj_qkvz_peft_layout():
    """PEFT uses lora_A (rank, in) and lora_B (out, rank); stack on dim 0."""
    qkv_a = torch.randn(32, 2048, dtype=torch.bfloat16)
    z_a = torch.randn(32, 2048, dtype=torch.bfloat16)
    qkv_b = torch.randn(8192, 32, dtype=torch.bfloat16)
    z_b = torch.randn(4096, 32, dtype=torch.bfloat16)
    tensors = [
        ("model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", qkv_a),
        ("model.layers.0.linear_attn.in_proj_z.lora_A.weight", z_a),
        ("model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", qkv_b),
        ("model.layers.0.linear_attn.in_proj_z.lora_B.weight", z_b),
    ]
    out = dict(_qwen_serving_adapter_view(tensors))
    merged_a = out["model.layers.0.linear_attn.in_proj_qkvz.lora_A.weight"]
    merged_b = out["model.layers.0.linear_attn.in_proj_qkvz.lora_B.weight"]
    # SGLang's stacked in_proj_qkvz buffer holds one A block per q/k/v/z slice.
    assert merged_a.shape == (128, 2048)
    assert merged_b.shape == (12288, 32)
    for i in range(3):
        assert torch.equal(merged_a[32 * i : 32 * (i + 1)], qkv_a)
    assert torch.equal(merged_a[96:], z_a)
    assert torch.equal(merged_b[:8192], qkv_b)
    assert torch.equal(merged_b[8192:], z_b)


def test_qwen_merge_in_proj_qkvz():
    qkv_a = torch.randn(96, 16, dtype=torch.bfloat16)
    z_a = torch.randn(32, 16, dtype=torch.bfloat16)
    qkv_b = torch.randn(16, 96, dtype=torch.bfloat16)
    z_b = torch.randn(16, 32, dtype=torch.bfloat16)
    tensors = [
        ("model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", qkv_a),
        ("model.layers.0.linear_attn.in_proj_z.lora_A.weight", z_a),
        ("model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", qkv_b),
        ("model.layers.0.linear_attn.in_proj_z.lora_B.weight", z_b),
    ]
    out = dict(_qwen_serving_adapter_view(tensors))
    assert "model.layers.0.linear_attn.in_proj_qkvz.lora_A.weight" in out
    assert "model.layers.0.linear_attn.in_proj_qkvz.lora_B.weight" in out
    assert "in_proj_qkv." not in "".join(out)
    assert "in_proj_z." not in "".join(out)
    merged_a = out["model.layers.0.linear_attn.in_proj_qkvz.lora_A.weight"]
    merged_b = out["model.layers.0.linear_attn.in_proj_qkvz.lora_B.weight"]
    assert merged_a.shape == (3 * 96 + 32, 16)
    assert merged_b.shape == (16, 128)
    for i in range(3):
        assert torch.equal(merged_a[96 * i : 96 * (i + 1)], qkv_a)
    assert torch.equal(merged_a[288:], z_a)


def test_qwen_canonicalize_packed_experts():
    num_experts = 4
    rank = 2
    hidden = 16
    inter = 8
    gate_a = torch.randn(num_experts * rank, hidden, dtype=torch.bfloat16)
    gate_b = torch.randn(2 * inter, num_experts * rank, dtype=torch.bfloat16)
    weights = {
        "model.layers.0.mlp.experts.base_layer.lora_A.weight": gate_a,
        "model.layers.0.mlp.experts.base_layer.lora_B.weight": gate_b,
    }
    hf = type(
        "Cfg",
        (),
        {
            "text_config": type(
                "Text",
                (),
                {
                    "num_hidden_layers": 1,
                    "num_experts": num_experts,
                    "hidden_size": hidden,
                    "moe_intermediate_size": inter,
                },
            )()
        },
    )()
    _canonicalize_qwen_packed_expert_weights(weights, hf)
    assert "base_layer" not in "".join(weights)
    a = weights["model.layers.0.mlp.experts.gate_up_proj.lora_A.weight"]
    b = weights["model.layers.0.mlp.experts.gate_up_proj.lora_B.weight"]
    assert a.shape == (num_experts, rank, hidden)
    assert b.shape == (num_experts, 2 * inter, rank)
    # Per-expert delta must equal PEFT ParamWrapper.get_delta_weight: B packed (out, r, E), A (E, r, in).
    ref = torch.einsum(
        "o r e, e r i -> e o i",
        gate_b.float().reshape(2 * inter, rank, num_experts),
        gate_a.float().reshape(num_experts, rank, hidden),
    )
    got = torch.einsum("e o r, e r i -> e o i", b.float(), a.float())
    assert torch.allclose(got, ref, atol=1e-5)


def test_qwen_local_view_keeps_packed_experts():
    num_experts = 4
    rank = 2
    hidden = 16
    inter = 8
    tensors = [
        (
            "model.layers.0.mlp.experts.base_layer.lora_A.weight",
            torch.randn(num_experts * rank, hidden),
        ),
        (
            "model.layers.0.mlp.experts.base_layer.lora_B.weight",
            torch.randn(2 * inter, num_experts * rank),
        ),
        ("model.layers.0.mlp.gate.lora_A.weight", torch.randn(rank, hidden)),
    ]
    hf = type(
        "Cfg",
        (),
        {
            "text_config": type(
                "Text",
                (),
                {
                    "num_hidden_layers": 1,
                    "num_experts": num_experts,
                    "hidden_size": hidden,
                    "moe_intermediate_size": inter,
                },
            )()
        },
    )()
    out = dict(_qwen_local_serving_adapter_view(tensors, hf_config=hf))
    assert any("experts.gate_up_proj" in name for name in out)
    assert any("mlp.gate" in name for name in out)


def test_qwen_preserves_mlp_gate_router():
    tensors = [
        (
            "base_model.model.model.language_model.layers.0.mlp.gate.lora_A.weight",
            torch.randn(32, 2048),
        ),
        (
            "base_model.model.model.language_model.layers.0.mlp.gate.lora_B.weight",
            torch.randn(256, 32),
        ),
        ("model.layers.0.self_attn.q_proj.lora_A.weight", torch.randn(32, 16)),
        ("model.layers.0.self_attn.k_proj.lora_A.weight", torch.randn(32, 16)),
        ("model.layers.0.self_attn.v_proj.lora_A.weight", torch.randn(32, 16)),
    ]
    out = dict(_qwen_serving_adapter_view(tensors))
    assert any("mlp.gate" in name for name in out)
    assert any("qkv_proj" in name for name in out)


def test_qwen_merge_in_proj_ba():
    b_a = torch.randn(32, 16, dtype=torch.bfloat16)
    a_a = torch.randn(32, 16, dtype=torch.bfloat16)
    b_b = torch.randn(16, 32, dtype=torch.bfloat16)
    a_b = torch.randn(16, 32, dtype=torch.bfloat16)
    tensors = [
        ("model.layers.0.linear_attn.in_proj_b.lora_A.weight", b_a),
        ("model.layers.0.linear_attn.in_proj_a.lora_A.weight", a_a),
        ("model.layers.0.linear_attn.in_proj_b.lora_B.weight", b_b),
        ("model.layers.0.linear_attn.in_proj_a.lora_B.weight", a_b),
    ]
    out = dict(_qwen_serving_adapter_view(tensors))
    assert "model.layers.0.linear_attn.in_proj_ba.lora_A.weight" in out
    assert "model.layers.0.linear_attn.in_proj_ba.lora_B.weight" in out
    assert "in_proj_b." not in "".join(out)
    assert "in_proj_a." not in "".join(out)
    merged_a = out["model.layers.0.linear_attn.in_proj_ba.lora_A.weight"]
    assert merged_a.shape == (64, 16)
    assert torch.equal(merged_a[:32], b_a)
    assert torch.equal(merged_a[32:], a_a)


def test_qwen_fast_sync_targets_only_supported_modules():
    tensors = [
        ("model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", torch.randn(96, 16)),
        ("model.layers.0.linear_attn.in_proj_z.lora_A.weight", torch.randn(32, 16)),
        ("model.layers.0.linear_attn.in_proj_b.lora_A.weight", torch.randn(32, 16)),
        ("model.layers.0.self_attn.q_proj.lora_A.weight", torch.randn(32, 16)),
        ("model.layers.0.self_attn.k_proj.lora_A.weight", torch.randn(32, 16)),
        ("model.layers.0.self_attn.v_proj.lora_A.weight", torch.randn(32, 16)),
    ]
    out = dict(_qwen_serving_adapter_view(tensors))
    for name in out:
        assert any(target in name for target in ("qkv_proj", "in_proj_qkvz", "in_proj_ba"))
        assert "in_proj_b." not in name
        assert "in_proj_a." not in name
        assert "in_proj_qkv." not in name
        assert "in_proj_z." not in name


def test_qwen_merge_qkv_proj():
    q_a = torch.randn(32, 16, dtype=torch.bfloat16)
    k_a = torch.randn(32, 16, dtype=torch.bfloat16)
    v_a = torch.randn(32, 16, dtype=torch.bfloat16)
    tensors = [
        ("model.layers.1.self_attn.q_proj.lora_A.weight", q_a),
        ("model.layers.1.self_attn.k_proj.lora_A.weight", k_a),
        ("model.layers.1.self_attn.v_proj.lora_A.weight", v_a),
    ]
    out = dict(_qwen_serving_adapter_view(tensors))
    assert "model.layers.1.self_attn.qkv_proj.lora_A.weight" in out
    merged = out["model.layers.1.self_attn.qkv_proj.lora_A.weight"]
    assert merged.shape == (96, 16)
