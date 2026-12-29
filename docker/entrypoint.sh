#!/usr/bin/env bash
set -e
# MOE mode (formerly gemma) - supports GRPO_ENV=moe and legacy GRPO_ENV=gemma
if [[ "${GRPO_ENV:-qwen}" == "moe" || "${GRPO_ENV:-qwen}" == "gemma" ]]; then
  if [[ ! -e /opt/venv-moe && -e /opt/venv-gemma ]]; then
    ln -sf /opt/venv-gemma /opt/venv-moe 2> /dev/null || true
  fi
  export VIRTUAL_ENV=/opt/venv-gemma
  export PATH=/opt/venv-gemma/bin:$PATH
  export SGLANG_ENABLE_JIT_DEEPGEMM=1
  export GEMMA4_LORA_SYNC_MODE="${GEMMA4_LORA_SYNC_MODE:-slow}"
  export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
  export SGLANG_DISABLE_TP_MEMORY_INBALANCE_CHECK=1
  export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0
  export PYTHONPATH="/opt/sglang-patched/python:/opt/toolkit/grpo-library/src:${PYTHONPATH:-}"
  echo "[grpo-entrypoint] MoE mode (GRPO_ENV=${GRPO_ENV}): venv-gemma (alias venv-moe) torch2.9.1 SGLANG_ENABLE_JIT_DEEPGEMM=1 GEMMA4_LORA_SYNC_MODE=${GEMMA4_LORA_SYNC_MODE} PYTHONPATH=${PYTHONPATH}"
else
  export VIRTUAL_ENV=/opt/venv
  export PATH=/opt/venv/bin:$PATH
  export SGLANG_DISABLE_TP_MEMORY_INBALANCE_CHECK=1
  export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0
  export SGLANG_ENABLE_JIT_DEEPGEMM=0
  export PYTHONPATH="/opt/toolkit/grpo-library/src:${PYTHONPATH:-}"
  export PYTHONPATH="$(echo "$PYTHONPATH" | tr ':' '\n' | grep -v "sglang-patched" | paste -sd: -)"
  echo "[grpo-entrypoint] Qwen mode: venv torch2.9.1 SGLANG_ENABLE_JIT_DEEPGEMM=0 PYTHONPATH=${PYTHONPATH}"
fi
# cuda-compat-12-8 (/usr/local/cuda/compat, first on LD_LIBRARY_PATH) lets CUDA 12.8 run on older host
# drivers (e.g. 535). On a driver that already supports 12.8 (R570+, e.g. 580) the compat libs break CUDA
# init with error 803 "unsupported display driver / cuda driver combination"; drop them there.
# GRPO_KEEP_CUDA_COMPAT=1 keeps them.
_drv_major=$(sed -n 's/.*Kernel Module[^0-9]*\([0-9][0-9]*\)\..*/\1/p' /proc/driver/nvidia/version 2>/dev/null | head -1)
if [[ -n "${_drv_major}" && "${_drv_major}" -ge 570 && "${GRPO_KEEP_CUDA_COMPAT:-0}" != "1" ]]; then
  export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '^/usr/local/cuda/compat/*$' | paste -sd: -)"
  echo "[grpo-entrypoint] host driver ${_drv_major}: not using /usr/local/cuda/compat"
fi
exec "$@"
