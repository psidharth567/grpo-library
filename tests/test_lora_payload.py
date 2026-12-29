"""patches/lora_payload.py: adapter-only sync drops only the frozen base embed/lm_head."""

from __future__ import annotations

import peft.utils.save_and_load as sal
import pytest
from torch import nn


def _peft_model():
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=300,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg)
    # what verl's all-linear-and-embedding expands to: every Linear + embed_tokens (+ lm_head)
    targets = [
        n for n, m in model.named_modules() if n and isinstance(m, (nn.Linear, nn.Embedding))
    ]
    assert "lm_head" in targets and "model.embed_tokens" in targets
    return get_peft_model(
        model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, target_modules=targets)
    )


def test_drops_only_base_embedding_layers():
    from grpo_library.patches.lora_payload import _no_embedding_layers

    model = _peft_model()
    with pytest.warns(UserWarning, match="save_embedding_layers"):
        full = sal.get_peft_model_state_dict(model)
    with _no_embedding_layers():
        slim = sal.get_peft_model_state_dict(model)
    assert sal.get_peft_model_state_dict is not None and not getattr(
        sal.get_peft_model_state_dict, "_grpo_no_embed", False
    ), "swap must be undone on exit"

    dropped = set(full) - set(slim)
    assert set(slim) <= set(full)
    assert sorted(k.split("base_model.model.")[-1] for k in dropped) == [
        "lm_head.base_layer.weight",
        "model.embed_tokens.base_layer.weight",
    ]
    # every LoRA factor, including the embedding and lm_head ones, is still sent
    assert all("lora_" in k for k in slim)
    assert any("embed_tokens.lora_embedding_A" in k for k in slim)
    assert any("lm_head.lora_B" in k for k in slim)
    for k in slim:
        assert slim[k].data_ptr() == full[k].data_ptr() or (slim[k] == full[k]).all()


def test_explicit_positional_argument_is_respected():
    from grpo_library.patches.lora_payload import _no_embedding_layers

    model = _peft_model()
    with _no_embedding_layers():
        explicit = sal.get_peft_model_state_dict(model, None, "default", False, True)
    assert any(k.endswith("embed_tokens.base_layer.weight") for k in explicit)


def test_disable_env(monkeypatch):
    from grpo_library.patches import lora_payload

    monkeypatch.setenv("GRPO_LORA_SYNC_BASE_EMBED", "1")
    assert not lora_payload._enabled()
    monkeypatch.delenv("GRPO_LORA_SYNC_BASE_EMBED")
    assert lora_payload._enabled()
