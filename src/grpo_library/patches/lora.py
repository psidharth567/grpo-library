"""Inject PEFT extras (modules_to_save) that verl does not pass through."""

from __future__ import annotations

import contextvars
import os
from typing import Any

_lora_extra: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "grpo_lora_extra", default=None
)
_PATCHED = False


def set_lora_extra(extra: dict[str, Any] | None) -> contextvars.Token:
    return _lora_extra.set(extra)


def reset_lora_extra(token: contextvars.Token) -> None:
    _lora_extra.reset(token)


def lora_extra_from_env() -> dict[str, Any] | None:
    raw = os.environ.get("GRPO_LORA_MODULES_TO_SAVE")
    if not raw:
        return None
    modules = [item.strip() for item in raw.split(",") if item.strip()]
    if not modules:
        return None
    return {"modules_to_save": modules}


def apply_lora_config_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return

    from peft import LoraConfig

    orig_init = LoraConfig.__init__

    def _patched_init(self, *args, **kwargs):
        extra = _lora_extra.get()
        if extra:
            for key, value in extra.items():
                if value is not None and key not in kwargs:
                    kwargs[key] = value
        return orig_init(self, *args, **kwargs)

    LoraConfig.__init__ = _patched_init  # type: ignore[method-assign]
    _PATCHED = True
