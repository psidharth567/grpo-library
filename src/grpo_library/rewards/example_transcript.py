"""Example transcript-level reward — user gets full conversation."""


def compute_score(
    transcript: list[dict],
    ground_truth: str,
    extra_info: dict | None = None,
    data_source: str | None = None,
) -> float:
    """
    Transcript: list of {"role": "system"|"user"|"assistant", "content": str}
    Example: check if final assistant message contains ground_truth inside \\boxed{}.
    You can implement any logic: use LLM judge, check tool calls, multi-turn correctness, etc.

    Args:
        transcript: Full conversation including system prompt (if set), user prompt, and assistant response(s).
                    For single-turn: [system?, user, assistant]
                    For multi-turn agent loop: [system, user, assistant, user (tool), assistant, ...]
        ground_truth: Expected answer string (from dataset reward_model.ground_truth)
        extra_info: Dataset extra_info dict
        data_source: Dataset name

    Returns:
        float reward (0.0 to 1.0). Can also return dict {"score": float, "reason": str} for logging.
    """
    if not transcript:
        return 0.0
    # Last assistant message is the final answer
    last = transcript[-1]
    response = last.get("content", "") if isinstance(last, dict) else str(last)

    # Simple boxed check (same as math.py but on transcript)
    import re

    # Extract \boxed{...}
    m = re.search(r"\\boxed\{([^}]+)\}", response)
    if not m:
        return 0.0
    answer = m.group(1).strip()
    # Normalize
    return 1.0 if answer == ground_truth.strip() else 0.0

    # Example dict return for detailed logging:
    # return {"score": 1.0 if answer == ground_truth.strip() else 0.0, "extracted": answer}
