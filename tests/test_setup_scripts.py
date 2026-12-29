"""The SGLang patch script must fail cleanly on a version it wasn't written for."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("patch") is None, reason="needs the patch command")
def test_sglang_patch_leaves_nothing_behind_when_it_does_not_apply(tmp_path):
    source, dest = tmp_path / "sglang", tmp_path / "out"
    (source / "srt").mkdir(parents=True)
    (source / "srt/server_args.py").write_text("something else\n")
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/setup_sglang_patched.sh"), str(dest)],
        env={**os.environ, "SGLANG_SRC": str(source)},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert not dest.exists()
    assert (source / "srt/server_args.py").read_text() == "something else\n"
