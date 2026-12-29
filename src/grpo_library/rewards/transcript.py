"""Transcript-level reward helpers — return entire conversation to user."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any


def build_transcript(
    prompt_msgs: list[dict], response_str: str, extra_info: dict | None = None
) -> list[dict]:
    transcript: list[dict] = []
    for m in prompt_msgs:
        transcript.append({"role": m.get("role", "user"), "content": m.get("content", "")})
    transcript.append({"role": "assistant", "content": response_str})
    if extra_info and extra_info.get("history"):
        # if extra_info already contains full history, prefer it
        hist = extra_info["history"]
        if isinstance(hist, list) and len(hist) > len(transcript):
            return hist
    return transcript


def adapt_reward_fn(user_fn: Callable) -> Callable:
    sig = inspect.signature(user_fn)
    params = set(sig.parameters.keys())
    wants_transcript = "transcript" in params or "conversation" in params or "messages" in params
    wants_prompt = "prompt" in params

    def wrapped(
        data_source: str,
        solution_str: str,
        ground_truth: str,
        extra_info: dict | None = None,
        **kwargs,
    ) -> Any:
        extra_info = extra_info or {}
        prompt = extra_info.get("prompt")
        if prompt is None:
            prompt = extra_info.get("prompt_msgs", [])
        if isinstance(prompt, str):
            prompt = [{"role": "user", "content": prompt}]
        prompt = list(prompt)  # parquet round trips return a numpy array
        # try to get prompt from extra_info if available, else empty
        if wants_transcript or "transcript" in params:
            # Reconstruct transcript from prompt + response
            # extra_info may contain raw prompt list under extra_info["prompt"]
            # Fallback to just solution_str if prompt missing
            if prompt:
                transcript = build_transcript(prompt, solution_str, extra_info)
            else:
                # prompt may be stringified in some managers; try to parse
                transcript = [
                    {"role": "user", "content": ""},
                    {"role": "assistant", "content": solution_str},
                ]
                # try to get prompt_str from kwargs if present
                if "prompt_str" in extra_info:
                    transcript[0]["content"] = extra_info["prompt_str"]
            kwargs_for_user: dict[str, Any] = {}
            # Map common param names
            if "transcript" in params:
                kwargs_for_user["transcript"] = transcript
            if "conversation" in params:
                kwargs_for_user["conversation"] = transcript
            if "messages" in params:
                kwargs_for_user["messages"] = transcript
            if "solution_str" in params:
                kwargs_for_user["solution_str"] = solution_str
            if "response" in params:
                kwargs_for_user["response"] = solution_str
            if "ground_truth" in params:
                kwargs_for_user["ground_truth"] = ground_truth
            if "data_source" in params:
                kwargs_for_user["data_source"] = data_source
            if "extra_info" in params:
                kwargs_for_user["extra_info"] = extra_info
            # Pass any remaining kwargs that match
            for k, v in kwargs.items():
                if k in params:
                    kwargs_for_user[k] = v
            # Also pass prompt if requested
            if wants_prompt and "prompt" not in kwargs_for_user:
                kwargs_for_user["prompt"] = prompt
            return user_fn(**kwargs_for_user)
        else:
            # Classic single-response mode: delegate directly
            # Support both old signature (solution_str, ground_truth) and new with extra_info
            call_kwargs: dict[str, Any] = {}
            if "data_source" in params:
                call_kwargs["data_source"] = data_source
            if "solution_str" in params:
                call_kwargs["solution_str"] = solution_str
            if "ground_truth" in params:
                call_kwargs["ground_truth"] = ground_truth
            if "extra_info" in params:
                call_kwargs["extra_info"] = extra_info
            # Fallback positional for legacy compute_score(solution_str, ground_truth)
            if not call_kwargs and len(params) >= 2:
                return user_fn(solution_str, ground_truth)
            return (
                user_fn(**call_kwargs)
                if call_kwargs
                else user_fn(solution_str, ground_truth, extra_info)
            )

    return wrapped


def load_reward_fn(
    path: str, name: str = "compute_score", use_transcript: bool = False
) -> Callable:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("custom_reward", Path(path).resolve())
    mod = importlib.util.module_from_spec(spec)  # type: ignore
    assert spec and spec.loader
    spec.loader.exec_module(mod)  # type: ignore
    fn = getattr(mod, name)
    if use_transcript:
        return adapt_reward_fn(fn)
    # Auto-detect: if fn signature contains transcript, wrap
    sig = inspect.signature(fn)
    if (
        "transcript" in sig.parameters
        or "conversation" in sig.parameters
        or "messages" in sig.parameters
    ):
        return adapt_reward_fn(fn)
    return fn
