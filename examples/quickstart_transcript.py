"""Quickstart: transcript reward + system prompt in 5 lines."""

import grpo_library.api as grpo


# 1. Define reward that sees full transcript
def my_reward(transcript: list[dict], ground_truth: str, extra_info=None) -> float:
    """transcript = [system?, user, assistant] or multi-turn [system, user, asst, tool, asst, ...]"""
    response = transcript[-1]["content"]
    # Check boxed answer
    import re

    m = re.search(r"\\boxed\{([^}]+)\}", response)
    return 1.0 if m and m.group(1).strip() == ground_truth.strip() else 0.0
    # Or return dict: {"score": 1.0, "reason": "correct"}


# 2. One-line train with system prompt
if __name__ == "__main__":
    grpo.train(
        reward_fn=my_reward,  # callable -> auto-pickled & wrapped to verl
        model="qwen3-8b",
        system_prompt="You are a math expert. Think step by step. Put final answer in \\boxed{}.",
        run_name="demo-transcript",
        n_rollouts=2,
        max_steps=2,
    )

# Alternative YAML way:
# reward:
#   path: /path/to/my_reward.py  # file with def compute_score(transcript, ground_truth): ...
#   name: compute_score
#   use_transcript: true
# data:
#   system_prompt: "You are helpful..."
