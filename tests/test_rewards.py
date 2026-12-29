from grpo_library.rewards.math import compute_score


def test_math_correct():
    assert compute_score(r"\boxed{42}", "42") == 1.0


def test_math_incorrect():
    assert compute_score(r"\boxed{41}", "42") == 0.0


def test_math_no_box():
    assert compute_score("no box here", "42") == 0.0
