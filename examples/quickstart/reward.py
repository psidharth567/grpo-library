"""A reward is one function. It runs in the reward workers, so keep it pure and fast."""

import re


def compute_score(solution_str: str, ground_truth: str, extra_info: dict | None = None) -> float:
    answers = re.findall(r"\\boxed\{([^{}]*)\}", solution_str)
    return float(bool(answers) and answers[-1].strip() == ground_truth)
