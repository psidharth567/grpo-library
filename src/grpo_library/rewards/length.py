"""Length penalties for RL rollouts.

Implements:
- DAPO-style soft overlong penalty: 0 if len <= max_len - buffer, linearly ramps to -penalty_factor at max_len.
- Linear small penalty: -coef * (len / max_len)
- Cosine scaled penalty: 0.5 * cos(pi * len/max_len) scaled (from TRL simple length control)

All helpers are pure and import-safe.
"""

from __future__ import annotations

import math


def soft_overlong_penalty(
    response_len: int, max_len: int, buffer_len: int = 512, penalty_factor: float = 1.0
) -> float:
    if buffer_len <= 0 or max_len <= 0:
        return 0.0
    expected_len = max_len - buffer_len
    if response_len <= expected_len:
        return 0.0
    exceed = response_len - expected_len
    return min(-exceed / buffer_len * penalty_factor, 0.0)


def linear_length_penalty(response_len: int, max_len: int, coef: float = 0.001) -> float:
    if max_len <= 0:
        return 0.0
    return -coef * (response_len / max_len)


def cosine_length_penalty(response_len: int, max_len: int, coef: float = 0.2) -> float:
    if max_len <= 0:
        return 0.0
    ratio = min(response_len / max_len, 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * ratio))
    return -coef * (1 - cosine)


def get_length_penalty(
    response_len: int,
    max_len: int,
    mode: str = "dapo_soft",
    coef: float = 1.0,
    buffer_len: int = 512,
) -> float:
    mode = mode.lower()
    if mode in ("dapo_soft", "soft", "overlong"):
        return soft_overlong_penalty(response_len, max_len, buffer_len, penalty_factor=coef)
    if mode == "linear":
        return linear_length_penalty(response_len, max_len, coef=coef)
    if mode == "cosine":
        return cosine_length_penalty(response_len, max_len, coef=coef)
    raise ValueError(f"Unknown length penalty mode {mode!r}")


def estimate_response_length(transcript: list[dict] | str) -> int:
    if isinstance(transcript, str):
        return len(transcript.split())
    if isinstance(transcript, list) and transcript:
        last = transcript[-1]
        content = last.get("content", "") if isinstance(last, dict) else str(last)
        return len(str(content).split())
    return 0
