"""Parse verl console-logger step lines (``step:N - key:val - ...``) into JSON.

Prints ``{"steps": {N: {metric: value}}, "warm_mean": {...}}`` where
``warm_mean`` averages every step after the first (step 1 includes CUDA-graph
capture / compile warm-up). Only timing, memory, throughput and a few
correctness metrics are kept.
"""

from __future__ import annotations

import json
import os
import re
import sys

KEEP = re.compile(
    r"^(timing_s/|timing_per_token_ms/|perf/|actor/(pg_loss|kl_loss|entropy|grad_norm|pg_clipfrac|ppo_kl)$"
    r"|critic/score/mean$|response_length/mean$|training/rollout_probs_diff)"
)
STEP_RE = re.compile(r"step:(\d+) - (.*)$")


def _keep(data: dict) -> dict[str, float]:
    return {
        k: round(float(v), 4)
        for k, v in data.items()
        if KEEP.search(k) and isinstance(v, (int, float))
    }


def parse(path: str) -> dict:
    """``path`` is the train log; ``<run>/ckpt/metrics.jsonl`` (file logger) wins if present."""
    steps: dict[int, dict[str, float]] = {}
    jsonl = os.path.join(os.path.dirname(path), "ckpt", "metrics.jsonl")
    if os.path.isfile(jsonl):
        with open(jsonl) as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    steps[int(rec["step"])] = _keep(rec["data"])
    with open(path, errors="replace") as fh:
        log_lines = [] if steps else fh.readlines()
    for line in log_lines:
        m = STEP_RE.search(line)
        if not m:
            continue
        metrics = {}
        for part in m.group(2).split(" - "):
            key, _, val = part.partition(":")
            key = key.strip()
            if not KEEP.search(key):
                continue
            try:
                metrics[key] = round(float(val), 4)
            except ValueError:
                pass
        steps[int(m.group(1))] = metrics
    warm = [v for k, v in sorted(steps.items()) if k > 1]
    keys = sorted({k for s in warm for k in s})
    warm_mean = {
        k: round(sum(s[k] for s in warm if k in s) / max(1, sum(k in s for s in warm)), 4)
        for k in keys
    }
    return {"steps": steps, "warm_mean": warm_mean, "exit": _exit_code(path)}


def _exit_code(path: str):
    with open(path, errors="replace") as fh:
        lines = fh.read().splitlines()
    for line in reversed(lines):
        if line.startswith("EXIT_CODE:"):
            return int(line.split(":", 1)[1])
    return None


if __name__ == "__main__":
    print(json.dumps(parse(sys.argv[1]), indent=1))
