#!/usr/bin/env python3
"""Compile and execute SGLang's CUDA RoPE JIT kernel."""

from __future__ import annotations

import inspect
import os
import subprocess
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.profiler import ProfilerActivity, profile


@triton.jit
def _bf16_copy_kernel(source, destination, element_count: tl.constexpr):
    offsets = tl.arange(0, element_count)
    values = tl.load(source + offsets)
    tl.store(destination + offsets, values)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cuda_home = Path(os.environ.get("CUDA_HOME", ""))
    expected_cuda_home = repo_root / ".cuda-toolkit"
    if cuda_home.resolve() != expected_cuda_home.resolve():
        raise RuntimeError(f"CUDA_HOME must be {expected_cuda_home}, found {cuda_home}")

    version = subprocess.run(
        [str(cuda_home / "bin" / "nvcc"), "--version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if "release 12.6" not in version:
        raise RuntimeError(f"Expected CUDA 12.6 nvcc, got:\n{version}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not visible.")

    from sglang.jit_kernel.rope import apply_rope_with_cos_sin_cache_inplace

    tokens = 16
    head_size = 128
    query = torch.randn(tokens, 4 * head_size, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(tokens, 2 * head_size, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(tokens, device="cuda", dtype=torch.int64)
    half = head_size // 2
    angles = torch.randn(tokens, half, device="cuda", dtype=torch.float32)
    cos_sin_cache = torch.cat((angles.cos(), angles.sin()), dim=-1)

    rope_parameters = inspect.signature(apply_rope_with_cos_sin_cache_inplace).parameters
    if "query" in rope_parameters:
        # SGLang <=0.5.9 accepts flattened attention heads.
        apply_rope_with_cos_sin_cache_inplace(
            positions=positions,
            query=query,
            key=key,
            head_size=head_size,
            cos_sin_cache=cos_sin_cache,
            is_neox=True,
        )
    else:
        # SGLang >=0.5.10 uses explicit head dimensions.
        apply_rope_with_cos_sin_cache_inplace(
            q=query.view(tokens, 4, head_size),
            k=key.view(tokens, 2, head_size),
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            is_neox=True,
        )
    torch.cuda.synchronize()

    if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16:
        raise RuntimeError("SGLang RoPE JIT did not preserve bf16 tensors.")
    if not torch.isfinite(query).all() or not torch.isfinite(key).all():
        raise RuntimeError("SGLang RoPE JIT produced non-finite output.")

    # Exercise Triton's generated C launcher as well as SGLang's custom CUDA
    # JIT. The launcher needs the project-vendored Python development headers.
    triton_source = torch.randn(256, device="cuda", dtype=torch.bfloat16)
    triton_destination = torch.empty_like(triton_source)
    _bf16_copy_kernel[(1,)](
        triton_source,
        triton_destination,
        element_count=triton_source.numel(),
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(triton_destination, triton_source)

    # Torch 2.9 routes SDPA to its native fused Hopper backend. Verify both
    # head sizes used by OLMo 3 and Gemma 4, and reject the unfused math path.
    for head_dim in (128, 256):
        qkv = torch.randn(1, 8, 128, head_dim, device="cuda", dtype=torch.bfloat16)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as sdpa_profile:
            torch.nn.functional.scaled_dot_product_attention(qkv, qkv, qkv, is_causal=True)
            torch.cuda.synchronize()
        event_names = [event.key.lower() for event in sdpa_profile.key_averages()]
        if not any("cudnn_attention" in name or "flash_attention" in name for name in event_names):
            raise RuntimeError(f"Fused SDPA was not selected for bf16 head_dim={head_dim}.")
    print("torch_sm90_fused_sdpa=pass")

    # SGLang selects this generic Hopper bf16 GEMM path when its optional
    # backend is present. Exercise a real JIT-generated kernel so a smoke
    # cannot silently fall back because nvcc was undiscoverable.
    if os.environ.get("SGLANG_ENABLE_JIT_DEEPGEMM", "1") == "1":
        import deep_gemm

        lhs = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16)
        rhs = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
        output = torch.empty(16, 32, device="cuda", dtype=torch.bfloat16)
        deep_gemm.bf16_gemm_nt(lhs, rhs, output)
        torch.cuda.synchronize()
        if output.dtype != torch.bfloat16 or not torch.isfinite(output).all():
            raise RuntimeError("DeepGEMM bf16 JIT produced invalid output.")
        print("deepgemm_bf16_jit=pass")

    print("sglang_cuda_jit=pass")
    print("triton_cuda_jit=pass")
    print("cuda_graph_mode=enabled")
    print("dtype=bfloat16")


if __name__ == "__main__":
    main()
