"""Unit tests for the bucketed nested summon patch (no GPU needed)."""

import importlib


def _reload():
    import sys

    sys.modules.pop("grpo_library.patches.bucketed_summon", None)
    return importlib.import_module("grpo_library.patches.bucketed_summon")


def test_disabled_by_env(monkeypatch):
    monkeypatch.setenv("GRPO_BUCKETED_SUMMON", "0")
    mod = _reload()
    assert mod._enabled() is False


def test_enabled_by_default(monkeypatch):
    monkeypatch.delenv("GRPO_BUCKETED_SUMMON", raising=False)
    mod = _reload()
    assert mod._enabled() is True


def test_int_env_defaults_and_parsing(monkeypatch):
    mod = _reload()
    assert mod._int_env("GRPO_SUMMON_BUCKET_LAYERS", 4) == 4
    monkeypatch.setenv("GRPO_SUMMON_BUCKET_LAYERS", "8")
    assert mod._int_env("GRPO_SUMMON_BUCKET_LAYERS", 4) == 8
    monkeypatch.setenv("GRPO_SUMMON_BUCKET_LAYERS", "bogus")
    assert mod._int_env("GRPO_SUMMON_BUCKET_LAYERS", 4) == 4


def test_normalize_lora_name():
    mod = _reload()
    assert (
        mod._normalize_lora_name("base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight")
        == "base_model.model.layers.0.self_attn.q_proj.lora_A.weight"
    )
    assert (
        mod._normalize_lora_name(
            "_fsdp_wrapped_module.base_model.model.embed_tokens.lora_embedding_A"
        )
        == "base_model.model.embed_tokens.lora_embedding_A"
    )


def test_tensors_equal_cpu():
    mod = _reload()
    try:
        import torch
    except Exception:
        return
    assert mod._tensors_equal(torch.ones(4), torch.ones(4)) is True
    assert mod._tensors_equal(torch.ones(4), torch.zeros(4)) is False
    assert mod._tensors_equal(torch.ones(4), torch.ones(5)) is False


def test_install_skipped_without_enable(monkeypatch):
    monkeypatch.setenv("GRPO_BUCKETED_SUMMON", "0")
    mod = _reload()
    mod.apply_bucketed_summon_patch()
    assert mod._INSTALLED is False


def test_bucket_slicing_covers_all():
    layer_bucket, n = 4, 48
    seen = []
    for i in range(0, n, layer_bucket):
        seen.extend(range(i, min(i + layer_bucket, n)))
    assert seen == list(range(n))
    assert len([list(range(i, min(i + layer_bucket, n))) for i in range(0, n, layer_bucket)]) == 12


def test_install_swaps_and_restores(monkeypatch):
    import sys
    import types

    mod = _reload()
    fake_utils = types.ModuleType("verl.utils.fsdp_utils")
    sentinel = object()

    def stock_fn(*a, **k):
        return sentinel

    fake_utils.layered_summon_lora_params = stock_fn
    fake_verl = types.ModuleType("verl")
    fake_verl_utils = types.ModuleType("verl.utils")
    fake_workers = types.ModuleType("verl.workers.fsdp_workers")
    monkeypatch.setitem(sys.modules, "verl", fake_verl)
    monkeypatch.setitem(sys.modules, "verl.utils", fake_verl_utils)
    monkeypatch.setitem(sys.modules, "verl.utils.fsdp_utils", fake_utils)
    monkeypatch.setitem(sys.modules, "verl.workers", types.ModuleType("verl.workers"))
    monkeypatch.setitem(sys.modules, "verl.workers.fsdp_workers", fake_workers)
    monkeypatch.delenv("GRPO_BUCKETED_SUMMON", raising=False)
    mod._INSTALLED = False
    mod._ORIG.clear()
    mod.apply_bucketed_summon_patch()
    assert mod._INSTALLED is True
    # layered_lora_complete stays the outermost wrapper around the bucketed replacement
    installed = fake_utils.layered_summon_lora_params
    assert installed._grpo_layered_complete_inner is mod._bucketed_layered_summon
    assert fake_workers.__dict__.get("layered_summon_lora_params") is None
    mod._restore_stock()
    # restore delegates to stock without stripping outer wrappers
    assert fake_utils.layered_summon_lora_params is installed
    assert mod._ORIG.get("restored") is True and mod._ORIG["stock"] is stock_fn
    mod._INSTALLED = False
    mod._ORIG.clear()


def test_ancestor_mapping_logic():
    layers = ["m.layers.0", "m.layers.1"]
    experts = [
        ("m.layers.0.mlp.experts.0.lora_A", 1),
        ("m.layers.1.mlp.experts.7.lora_B", 1),
        ("m.lm_head.lora_A", 1),
    ]
    covered, uncovered = {}, []
    for module_name, sub in experts:
        ancestor = None
        for orig in layers:
            if module_name == orig or module_name.startswith(orig + "."):
                ancestor = orig
                break
        if ancestor is None:
            uncovered.append(module_name)
        else:
            covered.setdefault(ancestor, []).append(module_name)
    assert covered == {
        "m.layers.0": ["m.layers.0.mlp.experts.0.lora_A"],
        "m.layers.1": ["m.layers.1.mlp.experts.7.lora_B"],
    }
    assert uncovered == ["m.lm_head.lora_A"]


def test_find_ancestor_with_three_tuples():
    """Regression: layer_targets are (orig, fixed, submodule) 3-tuples.

    v2 crashed live with 'too many values to unpack (expected 2)' because
    the ancestor loop unpacked 2-tuples. The helper must accept 3-tuples.
    """
    mod = _reload()
    layers = [
        ("m.layers.0", "fixed0", object()),
        ("m.layers.1", "fixed1", object()),
    ]
    assert mod._find_ancestor("m.layers.0.mlp.experts.0.lora_A", layers) == "m.layers.0"
    assert mod._find_ancestor("m.layers.1.mlp.experts.7.lora_B", layers) == "m.layers.1"
    assert mod._find_ancestor("m.lm_head.lora_A", layers) is None
