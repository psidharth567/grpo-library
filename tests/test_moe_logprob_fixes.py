"""Train/rollout log-prob parity fixes: packed GatedDeltaNet boundaries, buffer order (CPU)."""

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional


def test_packed_kwargs_matches_transformers_packing():
    from grpo_library.patches.packed_linear_attn import packed_kwargs

    lens = [5, 1, 9, 3]
    pos = torch.cat([torch.arange(n) for n in lens])[None]
    kw = packed_kwargs(pos)
    assert kw["cu_seq_lens_q"].tolist() == [0, 5, 6, 15, 18]
    assert kw["max_length_q"] == 9
    assert kw["seq_idx"].tolist() == [[i for i, n in enumerate(lens) for _ in range(n)]]
    try:
        from transformers.masking_utils import find_packed_sequence_indices
    except ImportError:
        pass
    else:
        assert torch.equal(kw["seq_idx"].long(), find_packed_sequence_indices(pos).long())
    assert packed_kwargs(torch.stack([pos] * 4)) is not None  # mrope (4, 1, T)
    assert packed_kwargs(torch.arange(7)[None]) is None  # single sequence: untouched
    assert packed_kwargs(pos.expand(2, -1)) is None  # padded batch: untouched


def test_seq_aware_conv_equals_per_sequence_conv():
    from grpo_library.patches.packed_linear_attn import packed_kwargs, seq_aware_causal_conv1d

    torch.manual_seed(0)
    lens, dim, k = [5, 1, 9, 3], 6, 4
    seq_idx = packed_kwargs(torch.cat([torch.arange(n) for n in lens])[None])["seq_idx"]
    x = torch.randn(1, dim, sum(lens), dtype=torch.float64)
    w = torch.randn(dim, k, dtype=torch.float64)
    b = torch.randn(dim, dtype=torch.float64)

    def conv(t):
        return F.silu(F.conv1d(t, w[:, None], b, padding=k - 1, groups=dim)[..., : t.shape[-1]])

    ref = torch.cat([conv(c) for c in x.split(lens, -1)], -1)
    assert torch.allclose(seq_aware_causal_conv1d(x, w, b, "silu", seq_idx), ref)
    # without seq_idx it is exactly the HF torch fallback (and leaks across boundaries)
    assert torch.equal(seq_aware_causal_conv1d(x, w, b, "silu", None), conv(x))
    assert not torch.allclose(conv(x), ref)


def test_sort_module_buffers_is_order_only():
    from grpo_library.patches.deterministic_buffers import sort_module_buffers

    m = torch.nn.Module()
    m.register_buffer("sliding_inv_freq", torch.arange(3.0), persistent=False)
    m.register_buffer("full_inv_freq", torch.arange(5.0), persistent=False)
    assert sort_module_buffers(m) == 1
    assert [n for n, _ in m.named_buffers()] == ["full_inv_freq", "sliding_inv_freq"]
    assert m.full_inv_freq.tolist() == [0, 1, 2, 3, 4]
    assert "full_inv_freq" in m._non_persistent_buffers_set
    assert sort_module_buffers(m) == 0


def test_kill_switches(monkeypatch):
    import grpo_library.patches.deterministic_buffers as db
    import grpo_library.patches.packed_linear_attn as pla

    monkeypatch.setenv("GRPO_PACKED_LINEAR_ATTN_FIX", "0")
    monkeypatch.setenv("GRPO_DETERMINISTIC_BUFFER_ORDER", "0")
    assert pla._enabled() is False and db._enabled() is False
    monkeypatch.delenv("GRPO_PACKED_LINEAR_ATTN_FIX")
    monkeypatch.delenv("GRPO_DETERMINISTIC_BUFFER_ORDER")
    assert pla._enabled() is True and db._enabled() is True
