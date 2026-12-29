"""Unit tests for transformers>=5.16 hetero-config compat (verl stubbed)."""

import sys
import types


def _stub_verl_monkey_patch():
    for name in list(sys.modules):
        if name.startswith("verl") or name == "grpo_library.patches.transformers_compat":
            del sys.modules[name]
    verl = types.ModuleType("verl")
    models = types.ModuleType("verl.models")
    transformers_ = types.ModuleType("verl.models.transformers")
    mp = types.ModuleType("verl.models.transformers.monkey_patch")
    calls = {}

    def fake_apply(model, *args, **kwargs):
        calls["model"] = model
        return "patched"

    mp.apply_monkey_patch = fake_apply
    workers = types.ModuleType("verl.workers")
    fsdp_workers = types.ModuleType("verl.workers.fsdp_workers")
    fsdp_workers.apply_monkey_patch = fake_apply
    verl.models = models
    models.transformers = transformers_
    transformers_.monkey_patch = mp
    verl.workers = workers
    workers.fsdp_workers = fsdp_workers
    for name, mod in {
        "verl": verl,
        "verl.models": models,
        "verl.models.transformers": transformers_,
        "verl.models.transformers.monkey_patch": mp,
        "verl.workers": workers,
        "verl.workers.fsdp_workers": fsdp_workers,
    }.items():
        sys.modules[name] = mod
    return mp, fsdp_workers, calls


class _FakeTextConfig:
    allow_global_per_layer_attribute_access = False


class _FakeConfig:
    def __init__(self):
        self.text_config = _FakeTextConfig()


class _FakeModel:
    def __init__(self):
        self.config = _FakeConfig()


def test_hetero_flag_enabled_and_delegates():
    mp, fsdp_workers, calls = _stub_verl_monkey_patch()
    import grpo_library.patches.transformers_compat as compat

    compat._INSTALLED = False
    compat.apply_transformers_compat_patches()
    assert mp.apply_monkey_patch is fsdp_workers.apply_monkey_patch
    model = _FakeModel()
    assert model.config.text_config.allow_global_per_layer_attribute_access is False
    assert mp.apply_monkey_patch(model) == "patched"
    assert calls["model"] is model
    assert model.config.text_config.allow_global_per_layer_attribute_access is True


def test_idempotent():
    import grpo_library.patches.transformers_compat as compat

    compat.apply_transformers_compat_patches()
    compat.apply_transformers_compat_patches()


def test_grouped_mm_forced_and_logged(capsys):
    mp, _, _ = _stub_verl_monkey_patch()
    import grpo_library.patches.transformers_compat as compat

    compat._INSTALLED = False
    compat.apply_transformers_compat_patches()
    model = _FakeModel()
    assert getattr(model.config, "_experts_implementation", None) is None
    mp.apply_monkey_patch(model)
    assert model.config._experts_implementation == "grouped_mm"
    assert model.config.text_config._experts_implementation == "grouped_mm"
    out = capsys.readouterr().out
    assert "_experts_implementation=grouped_mm" in out
    assert "gdn=" in out


def test_grouped_mm_respects_explicit_impl():
    import grpo_library.patches.transformers_compat as compat

    class Cfg:
        _experts_implementation = "deepgemm"

    assert compat._force_grouped_mm_experts(Cfg()) == "deepgemm"
