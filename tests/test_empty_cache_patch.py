"""patches/empty_cache.py: the fsdp_workers binding runs one round unless configured."""

from __future__ import annotations

import sys
import types


def test_single_round(monkeypatch):
    calls = []
    fake = types.ModuleType("verl.workers.fsdp_workers")
    fake.aggressive_empty_cache = lambda force_sync=True, max_retries=3: calls.append(
        (force_sync, max_retries)
    )
    monkeypatch.setitem(sys.modules, "verl", types.ModuleType("verl"))
    monkeypatch.setitem(sys.modules, "verl.workers", types.ModuleType("verl.workers"))
    monkeypatch.setitem(sys.modules, "verl.workers.fsdp_workers", fake)
    from grpo_library.patches.empty_cache import install_single_round_empty_cache

    install_single_round_empty_cache()
    install_single_round_empty_cache()  # idempotent
    fake.aggressive_empty_cache(force_sync=True)
    monkeypatch.setenv("GRPO_EMPTY_CACHE_RETRIES", "3")
    fake.aggressive_empty_cache()
    fake.aggressive_empty_cache(max_retries=2)
    assert calls == [(True, 1), (True, 3), (True, 2)]
