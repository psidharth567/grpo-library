"""Gemma-4 / SGLang runtime paths shared by shell activation and Ray workers."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def sglang_modern_dir(root: Path | None = None) -> Path:
    base = root or repo_root()
    return base / ".deps" / "sglang-0.5.12"


def sglang_patched_python(root: Path | None = None) -> Path:
    """Python root of the SGLang copy made by scripts/setup_sglang_patched.sh."""
    patched_root = os.environ.get(
        "SGLANG_PATCHED_DIR", str((root or repo_root()) / ".deps" / "sglang-patched")
    )
    return Path(patched_root) / "python"


def build_pythonpath(root: Path | None = None) -> str:
    """Import order: patched SGLang, then stock SGLang, then this package."""
    base = root or repo_root()
    entries: list[str] = []

    patched = sglang_patched_python(base)
    # Gemma-4 MoE LoRA layers live in the patched copy regardless of sync transport.
    if (patched / "sglang" / "srt" / "weight_sync" / "lora_fast_sync.py").is_file():
        entries.append(str(patched))

    modern = sglang_modern_dir(base)
    if (modern / "sglang").is_dir():
        entries.append(str(modern))

    entries.append(str(base / "src"))
    return ":".join(entries)


def gemma_ray_env_vars(root: Path | None = None) -> dict[str, str]:
    """Environment variables Ray workers need for Gemma-4 MoE + SGLang fast sync."""
    base = root or repo_root()
    env: dict[str, str] = {
        "PYTHONPATH": build_pythonpath(base),
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": os.environ.get(
            "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "1"
        ),
        "CUDA_DEVICE_MAX_CONNECTIONS": os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "1"),
        "TOKENIZERS_PARALLELISM": "false",
        "SGLANG_ENABLE_JIT_DEEPGEMM": os.environ.get("SGLANG_ENABLE_JIT_DEEPGEMM", "1"),
        "HF_HOME": os.environ.get("HF_HOME", str(base / ".cache" / "huggingface")),
        "GRPO_GEMMA_FAST_STRICT": os.environ.get("GRPO_GEMMA_FAST_STRICT", "1"),
        "GRPO_GEMMA_FAST_FALLBACK": os.environ.get("GRPO_GEMMA_FAST_FALLBACK", "0"),
        "GEMMA4_LORA_SYNC_MODE": os.environ.get("GEMMA4_LORA_SYNC_MODE", "fast"),
    }

    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        env["CUDA_HOME"] = cuda_home
        env["CUDA_PATH"] = os.environ.get("CUDA_PATH", cuda_home)
        env["CUDACXX"] = os.environ.get("CUDACXX", f"{cuda_home}/bin/nvcc")

    ld_path = os.environ.get("LD_LIBRARY_PATH")
    # Propagate torch CUDA libs like activate_gemma_env.sh does
    torch_lib = None
    for venv in (base / ".venv-gemma", base / ".venv"):
        candidate = venv / "lib"
        # glob python*/site-packages/torch/lib
        import glob as _glob

        for cand in _glob.glob(str(candidate / "python*" / "site-packages" / "torch" / "lib")):
            if Path(cand).is_dir():
                torch_lib = cand
                break
        if torch_lib:
            break
    if torch_lib:
        if ld_path:
            env["LD_LIBRARY_PATH"] = f"{torch_lib}:{ld_path}"
        else:
            env["LD_LIBRARY_PATH"] = torch_lib
        # also propagate nvidia libs
        import glob as _glob

        site_pkg = str(Path(torch_lib).parent.parent)
        for nvidia_lib in _glob.glob(f"{site_pkg}/nvidia/*/lib"):
            if Path(nvidia_lib).is_dir():
                env["LD_LIBRARY_PATH"] = f"{nvidia_lib}:{env['LD_LIBRARY_PATH']}"
    elif ld_path:
        env["LD_LIBRARY_PATH"] = ld_path

    cpath = os.environ.get("CPATH")
    if cpath:
        env["CPATH"] = cpath

    # Propagate SGLang sidecar readiness flag
    if (base / ".deps" / "sglang-0.5.12" / "sglang").is_dir():
        env.setdefault("SGLANG_MODERN_READY", "1")

    return env


def apply_gemma_pythonpath(root: Path | None = None) -> str:
    path = build_pythonpath(root)
    os.environ["PYTHONPATH"] = path
    return path
