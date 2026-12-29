FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04
LABEL org.opencontainers.image.source="https://github.com/psidharth567/grpo-library" \
    org.opencontainers.image.title="grpo-library" \
    org.opencontainers.image.description="GRPO + LoRA: verl, SGLang, FSDP (CUDA 12.8, torch 2.9.1)" \
    org.opencontainers.image.base.name="nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04"
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git git-lfs rsync cuda-compat-12-8 libibverbs1 ibverbs-providers librdmacm1 libnuma1 hwloc numactl pciutils kmod libtcmalloc-minimal4 && rm -rf /var/lib/apt/lists/* && git lfs install
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
# UV_NO_CACHE: an earlier image carried an 11 GB uv download cache in its layers.
ENV PATH=/root/.local/bin:$PATH UV_NO_CACHE=1
RUN uv python install 3.11
ENV CUDA_HOME=/usr/local/cuda CUDACXX=/usr/local/cuda/bin/nvcc LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/cuda/lib64:${LD_LIBRARY_PATH} NVIDIA_DRIVER_CAPABILITIES=compute,utility,video NCCL_NVLS_ENABLE=1 TORCH_CUDA_ARCH_LIST=9.0a GRPO_WEIGHTS_DIR=/weights HF_HOME=/cache HF_XET_CACHE=/cache/.cache/xet HUGGINGFACE_HUB_CACHE=/cache/hub PIP_NO_CACHE_DIR=1 UV_LINK_MODE=copy RAY_NUM_CPUS=32 SGLANG_ENABLE_JIT_DEEPGEMM=0

# --- Third-party dependencies (rarely change; kept above the source COPYs so
# editing grpo-library does not invalidate this multi-GB layer). ---
# One venv. /opt/venv and /opt/venv-gemma used to be two byte-identical 12 GB
# installs; MoE vs dense mode only differs in env vars (see entrypoint.sh), so
# /opt/venv-gemma is now a symlink kept for scripts that reference it.
# flash-attn and causal-conv1d are pinned by release URL + sha256 in requirements.lock.txt
# (no gitignored containers/wheels/ needed; a fresh clone builds).
COPY docker/requirements.lock.txt /tmp/requirements.lock.txt
RUN uv venv --python 3.11 /opt/venv && ln -sfn /opt/venv /opt/venv-gemma && \
    uv pip install --python /opt/venv/bin/python --no-deps \
      --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match \
      -r /tmp/requirements.lock.txt && \
    /opt/venv/bin/python -c "import torch, sglang, sgl_kernel, flash_attn, flash_attn_3, transformers, peft, causal_conv1d, causal_conv1d_cuda; print('deps ok', torch.__version__, sglang.__version__, transformers.__version__, causal_conv1d.__version__)"
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH

# Second SGLang copy with LoRA support for MoE, Gemma 4 and Qwen3.5 (GRPO_ENV=moe). Made before the
# stock package is patched below, because the patch is written against the released files.
COPY scripts/setup_sglang_patched.sh /tmp/build/scripts/
COPY docker/sglang-moe-lora.patch /tmp/build/docker/
RUN PYTHON=/opt/venv/bin/python bash /tmp/build/scripts/setup_sglang_patched.sh /opt/sglang-patched

# SGLang: make the optional `kernels` hub registration tolerant.
COPY docker/patch_sglang_kernels.py /tmp/patch_sglang_kernels.py
RUN python3 /tmp/patch_sglang_kernels.py
# Hybrid-SWA KV pools honour --enable-memory-saver (Gemma4 KV is released during training).
# Also part of sglang-moe-lora.patch; here for the stock copy.
COPY docker/sglang-swa-memory-saver.patch /tmp/sglang-swa-memory-saver.patch
RUN cd /opt/venv/lib/python3.11/site-packages && patch -p1 --dry-run < /tmp/sglang-swa-memory-saver.patch && patch -p1 < /tmp/sglang-swa-memory-saver.patch
# LoRA CUDA-IPC tensors open on the receiving TP rank's own GPU (no extra context on GPU 0); also part of sglang-moe-lora.patch.
COPY docker/sglang-lora-ipc-own-device.patch /tmp/sglang-lora-ipc-own-device.patch
RUN cd /opt/venv/lib/python3.11/site-packages && patch -p1 --dry-run < /tmp/sglang-lora-ipc-own-device.patch && patch -p1 < /tmp/sglang-lora-ipc-own-device.patch
RUN /opt/venv/bin/python -c "from sglang.srt.managers.io_struct import ContinueGenerationReqInput; print('io_struct ok')"

# --- Patched verl (changes occasionally). ---
ENV SGLANG_PATCHED_DIR=/opt/sglang-patched GEMMA4_LORA_SYNC_MODE=slow RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/opt/sglang-patched/python:/opt/toolkit/grpo-library/src
WORKDIR /opt/toolkit
COPY patches ./grpo-library/patches
COPY scripts/setup_verl_patched.sh ./grpo-library/scripts/setup_verl_patched.sh
RUN VENV_PYTHON=/opt/venv/bin/python UV_BIN=/root/.local/bin/uv bash ./grpo-library/scripts/setup_verl_patched.sh

# --- grpo-library itself (changes often; cheap layers). ---
COPY pyproject.toml ./grpo-library/pyproject.toml
COPY README.md ./grpo-library/README.md
COPY src ./grpo-library/src
COPY scripts ./grpo-library/scripts
COPY configs ./grpo-library/configs
RUN uv pip install --python /opt/venv/bin/python --no-deps -e ./grpo-library
RUN GRPO_ENV=moe bash ./grpo-library/scripts/verify-grpo-image.sh || echo "WARN: verify-grpo-image skipped (no GPU at build time)"
COPY docker/entrypoint.sh /usr/local/bin/grpo-entrypoint.sh
RUN chmod +x /usr/local/bin/grpo-entrypoint.sh
WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/grpo-entrypoint.sh"]
CMD ["bash"]
