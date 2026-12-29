import os

from grpo_library.config import load_config
from grpo_library.launcher import _apply_rollout_env_defaults, _set_file_logger_path

DENSE = "configs/examples/qwen3-8b-grpo-smoke.yaml"
GEMMA = "configs/examples/gemma4-26b-ep8-default-sync-verify.yaml"
QWEN_MOE = "configs/examples/qwen35-35b-a3b-ep8-default-sync-verify.yaml"


def test_memory_saver_defaults_on_for_dense(monkeypatch):
    monkeypatch.delenv("GRPO_SGLANG_MEMORY_SAVER", raising=False)
    _apply_rollout_env_defaults(load_config(DENSE))
    assert os.environ["GRPO_SGLANG_MEMORY_SAVER"] == "1"


def test_memory_saver_defaults_on_for_gemma(monkeypatch):
    monkeypatch.delenv("GRPO_SGLANG_MEMORY_SAVER", raising=False)
    _apply_rollout_env_defaults(load_config(GEMMA))
    assert os.environ["GRPO_SGLANG_MEMORY_SAVER"] == "1"


def test_memory_saver_defaults_on_for_qwen_moe_under_moe_env(monkeypatch):
    # GRPO_ENV=moe makes _is_moe_model/_is_gemma_model true for every model; must not matter here
    monkeypatch.setenv("GRPO_ENV", "moe")
    monkeypatch.delenv("GRPO_SGLANG_MEMORY_SAVER", raising=False)
    _apply_rollout_env_defaults(load_config(QWEN_MOE))
    assert os.environ["GRPO_SGLANG_MEMORY_SAVER"] == "1"


def test_memory_saver_explicit_value_respected(monkeypatch):
    monkeypatch.setenv("GRPO_SGLANG_MEMORY_SAVER", "0")
    _apply_rollout_env_defaults(load_config(DENSE))
    assert os.environ["GRPO_SGLANG_MEMORY_SAVER"] == "0"


def test_file_logger_path_per_run_and_rotates(monkeypatch, tmp_path):
    monkeypatch.delenv("VERL_FILE_LOGGER_PATH", raising=False)
    monkeypatch.delenv("_GRPO_FILE_LOGGER_AUTO", raising=False)
    run1, run2 = tmp_path / "run1", tmp_path / "run2"
    run1.mkdir()
    run2.mkdir()
    _set_file_logger_path(run1)
    assert os.environ["VERL_FILE_LOGGER_PATH"] == str(run1 / "metrics.jsonl")
    (run1 / "metrics.jsonl").write_text('{"step": 1}\n')
    _set_file_logger_path(run2)  # second in-process run gets its own file
    assert os.environ["VERL_FILE_LOGGER_PATH"] == str(run2 / "metrics.jsonl")
    _set_file_logger_path(run1)  # resume of run1: old metrics kept, not truncated
    assert (run1 / "metrics.1.jsonl").read_text() == '{"step": 1}\n'
    assert not (run1 / "metrics.jsonl").exists()


def test_file_logger_user_path_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("VERL_FILE_LOGGER_PATH", "/custom/metrics.jsonl")
    monkeypatch.delenv("_GRPO_FILE_LOGGER_AUTO", raising=False)
    _set_file_logger_path(tmp_path)
    assert os.environ["VERL_FILE_LOGGER_PATH"] == "/custom/metrics.jsonl"


def test_rollout_log_probs_opt_in(monkeypatch):
    from grpo_library.launcher import build_verl_overrides

    cfg = load_config(DENSE)
    monkeypatch.delenv("GRPO_ROLLOUT_LOG_PROBS", raising=False)
    assert "actor_rollout_ref.rollout.calculate_log_probs=True" not in build_verl_overrides(cfg)
    monkeypatch.setenv("GRPO_ROLLOUT_LOG_PROBS", "1")
    assert "actor_rollout_ref.rollout.calculate_log_probs=True" in build_verl_overrides(cfg)


def test_fused_lora_logprobs_opt_in(monkeypatch):
    from grpo_library.launcher import build_verl_overrides

    cfg = load_config(DENSE)
    monkeypatch.delenv("GRPO_FUSED_LORA_LOGPROBS", raising=False)
    monkeypatch.delenv("GRPO_FUSED_LORA_BACKEND", raising=False)
    default = build_verl_overrides(cfg)
    assert not any("use_fused_kernels" in o or "fused_kernel_options" in o for o in default)
    monkeypatch.setenv("GRPO_FUSED_LORA_LOGPROBS", "1")
    on = build_verl_overrides(cfg)
    assert "actor_rollout_ref.model.use_fused_kernels=True" in on
    assert "actor_rollout_ref.model.fused_kernel_options.impl_backend=triton" in on
    # Opt-in adds exactly the two overrides; everything else is byte-identical.
    assert [o for o in on if "fused_kernel" not in o] == default


def test_fsdp2_opt_in(monkeypatch):
    import warnings

    from grpo_library.launcher import build_verl_overrides

    monkeypatch.delenv("GRPO_ENABLE_FSDP2", raising=False)
    cfg = load_config(DENSE)
    assert cfg.actor.fsdp_strategy == "fsdp"
    default = build_verl_overrides(cfg)
    monkeypatch.setenv("GRPO_ENABLE_FSDP2", "1")
    assert build_verl_overrides(cfg) == default  # env alone changes nothing for fsdp configs
    assert default[-1] != "actor_rollout_ref.actor.strategy=fsdp2"

    cfg2 = cfg.model_copy(update={"actor": cfg.actor.model_copy(update={"fsdp_strategy": "fsdp2"})})
    monkeypatch.delenv("GRPO_ENABLE_FSDP2", raising=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        off = build_verl_overrides(cfg2)
    assert any("GRPO_ENABLE_FSDP2" in str(w.message) for w in caught)
    strategies = [o for o in off if o.startswith("actor_rollout_ref.actor.strategy=")]
    assert strategies[-1] == "actor_rollout_ref.actor.strategy=fsdp"  # unchanged: last one wins
    monkeypatch.setenv("GRPO_ENABLE_FSDP2", "1")
    on = build_verl_overrides(cfg2)
    strategies = [o for o in on if o.startswith("actor_rollout_ref.actor.strategy=")]
    assert strategies and set(strategies) == {"actor_rollout_ref.actor.strategy=fsdp2"}
    # Only the dense strategy override flips; everything else is byte-identical.
    assert [o for o in on if "strategy=" not in o] == [o for o in off if "strategy=" not in o]


def test_logger_config_metrics_jsonl(monkeypatch):
    from grpo_library.launcher import _logger_config

    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    cfg = load_config(DENSE)
    assert _logger_config(cfg) == '["console","file"]'  # default unchanged
    cfg_off = cfg.model_copy(
        update={"logging": cfg.logging.model_copy(update={"metrics_jsonl": False})}
    )
    assert _logger_config(cfg_off) == '["console"]'


def test_warn_unsupported_overrides():
    import warnings

    from grpo_library.launcher import _warn_unsupported_overrides

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _warn_unsupported_overrides(["actor_rollout_ref.rollout.n=8"])
        assert not w
        _warn_unsupported_overrides(
            ["actor_rollout_ref.rollout.over_sample_rate=0.1", "+use_legacy_worker_impl=disable"]
        )
        msgs = " ".join(str(x.message) for x in w)
        assert "over_sample_rate" in msgs and "legacy" in msgs


def test_gemma_expert_ranks_only_for_moe(tmp_path):
    import json

    from grpo_library.launcher import _gemma_overrides

    cfg = load_config(GEMMA)

    def ranks(text_config):
        d = tmp_path / str(len(list(tmp_path.iterdir())))
        d.mkdir()
        (d / "config.json").write_text(
            json.dumps({"model_type": "gemma4", "text_config": text_config})
        )
        return [o for o in _gemma_overrides(cfg, str(d)) if "expert_rank=" in o]

    # dense Gemma4 (E2B/E4B/31B): no per-expert ranks, so verl keeps lora.rank for mlp.*_proj
    assert ranks({"enable_moe_block": False, "num_experts": None, "top_k_experts": None}) == []
    # MoE (26B-A4B): r // top_k for experts and shared MLP, as before
    moe = ranks({"enable_moe_block": True, "num_experts": 128, "top_k_experts": 8})
    r = cfg.lora.rank
    assert moe == [
        f"+actor_rollout_ref.model.lora.expert_rank={r // 8}",
        f"+actor_rollout_ref.model.lora.shared_expert_rank={r // 8}",
    ]
    # unreadable config: old fallback (4)
    assert [o for o in _gemma_overrides(cfg, str(tmp_path / "missing")) if "expert_rank=" in o] == [
        "+actor_rollout_ref.model.lora.expert_rank=4",
        "+actor_rollout_ref.model.lora.shared_expert_rank=4",
    ]


def test_overlong_prompt_filter_follows_config(monkeypatch):
    from grpo_library.launcher import build_verl_overrides

    cfg = load_config(DENSE)
    monkeypatch.delenv("GRPO_SKIP_REFILTER", raising=False)
    flt = [o for o in build_verl_overrides(cfg) if o.startswith("data.filter_overlong_prompts=")]
    assert flt and flt[-1] == f"data.filter_overlong_prompts={cfg.data.filter_overlong_prompts}"
    monkeypatch.setenv("GRPO_SKIP_REFILTER", "1")
    flt = [o for o in build_verl_overrides(cfg) if o.startswith("data.filter_overlong_prompts=")]
    assert flt[-1] == "data.filter_overlong_prompts=False"


def test_fused_logprobs_default_only_for_dense_qwen3(monkeypatch, tmp_path):
    import json

    from grpo_library.launcher import _apply_rollout_env_defaults

    cfg = load_config(DENSE)

    def run(config_json, env=None, name=None):
        d = tmp_path / str(len(list(tmp_path.iterdir())))
        d.mkdir()
        (d / "config.json").write_text(json.dumps(config_json))
        c = cfg.model_copy(
            update={
                "model": cfg.model.model_copy(
                    update={"path": str(d), **({"name": name} if name else {})}
                )
            }
        )
        monkeypatch.delenv("GRPO_FUSED_LORA_LOGPROBS", raising=False)
        monkeypatch.delenv("GRPO_ENV", raising=False)
        if env is not None:
            monkeypatch.setenv("GRPO_FUSED_LORA_LOGPROBS", env)
        _apply_rollout_env_defaults(c)
        return os.environ.get("GRPO_FUSED_LORA_LOGPROBS")

    assert run({"model_type": "qwen3"}) == "1"
    assert run({"model_type": "qwen3"}, env="0") == "0"  # explicit opt-out wins
    assert run({"model_type": "qwen3_moe", "num_experts": 128}) is None
    assert run({"model_type": "gemma4", "text_config": {"final_logit_softcapping": 30.0}}) is None
    assert run({"model_type": "qwen3_vl", "vision_config": {}}) is None
    assert run({"model_type": "llama"}) is None  # not validated yet
    assert run({"model_type": "qwen3"}, name="qwen3-30b-a3b") is None  # MoE by name
