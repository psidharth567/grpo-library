"""CPU-only checks for the CUDA-IPC multi-consumer counter release (patches/ipc_collect.py)."""

from __future__ import annotations

import os
import struct
import uuid

import pytest

from grpo_library.patches import ipc_collect as ic

pytestmark = pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="needs /dev/shm")


@pytest.fixture
def counter_file():
    name = f"/grpo_test_ipc_{uuid.uuid4().hex}"
    path = "/dev/shm/" + name.lstrip("/")
    with open(path, "wb") as f:
        f.write(b"\0" * (ic._HDR + 8 * 16))
    yield name.encode(), path
    os.unlink(path)


def _set(path: str, slot: int, value: int) -> None:
    with open(path, "r+b") as f:
        f.seek(ic._HDR + 8 * slot)
        f.write(struct.pack("<q", value))


def test_releases_only_when_all_consumers_done(counter_file):
    handle, path = counter_file
    _set(path, 0, 1 - 4)  # all 4 TP consumers released
    _set(path, 1, 1 - 2)  # 2 of 4 still hold it
    _set(path, 2, 7)  # unexpected -> dropped, untouched
    zeroed, keep = ic._release_ready([(handle, 0, 4), (handle, 1, 4), (handle, 2, 4)])
    assert zeroed == 1
    assert keep == [(handle, 1, 4)]
    assert ic._counter(handle, 0) == 0
    assert ic._counter(handle, 1) == -1
    assert ic._counter(handle, 2) == 7


def test_missing_counter_file_is_ignored():
    assert ic._counter(b"/grpo_test_ipc_does_not_exist", 0) is None
    assert ic._release_ready([(b"/grpo_test_ipc_does_not_exist", 0, 4)]) == (0, [])


def test_disabled_by_env(monkeypatch):
    monkeypatch.setenv("GRPO_IPC_COLLECT", "0")
    assert not ic._enabled()
    monkeypatch.delenv("GRPO_IPC_COLLECT")
    assert ic._enabled()
