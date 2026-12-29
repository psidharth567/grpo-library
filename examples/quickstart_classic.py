"""Classic single-response reward (backward compat)."""


def compute_score(solution_str: str, ground_truth: str, extra_info=None) -> float:
    import re

    m = re.search(r"\\boxed\{([^}]+)\}", solution_str)
    return 1.0 if m and m.group(1).strip() == ground_truth.strip() else 0.0
