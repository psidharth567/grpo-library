"""patches/lora_fast_collect.py: shard-gathered LoRA == stock collect (CPU/gloo, world 2; full + layered_summon; dense, Qwen3.5-MoE-VL, Gemma4-MoE, Gemma4-dense w/ per-layer inputs)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys

import pytest


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("model", ["qwen3", "qwen35moe", "gemma4moe", "gemma4dense"])
def test_fast_collect_matches_stock_gloo(model):
    """Full and layered_summon paths == verl stock (keys, order, torch.equal), dense + MoE/VL."""
    harness = os.path.join(os.path.dirname(__file__), "lora_fast_collect_harness.py")
    env = dict(os.environ, MASTER_PORT=str(_free_port()), CUDA_VISIBLE_DEVICES="")
    r = subprocess.run(
        [sys.executable, harness, "--backend", "gloo", "--model", model],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    assert "OVERALL PASS" in r.stdout and "FAIL" not in r.stdout, r.stdout[-4000:]
