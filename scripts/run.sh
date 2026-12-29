#!/usr/bin/env bash
# Run a grpo-lib command in the training image.
#
# Usage:  scripts/run.sh CONFIG [train|prepare-data] [extra grpo-lib args...]
#
# The current directory is mounted at /workspace and is the working directory, so relative paths
# in the config (data, reward, output_dir) mean the same as on the host.
#
# Env:
#   IMAGE     image to run (default: grpo-library:latest, see scripts/build.sh)
#   GPUS      comma list of GPU ids, e.g. 0,1,2,3 (default: all)
#   HF_HOME   Hugging Face cache on the host (default: ~/.cache/huggingface)
#   GRPO_ENV  qwen | moe (default: chosen from the model name)
#   HF_TOKEN, WANDB_API_KEY and every GRPO_* variable are forwarded if set.
set -euo pipefail

CONFIG="${1:?usage: scripts/run.sh CONFIG [train|prepare-data] [args...]}"
COMMAND="${2:-train}"
shift; shift || true
[[ -f "${CONFIG}" ]] || { echo "error: config not found: ${CONFIG}" >&2; exit 2; }
[[ "${CONFIG}" != /* ]] || { echo "error: give the config as a path relative to the current directory" >&2; exit 2; }

IMAGE="${IMAGE:-grpo-library:latest}"
HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
mkdir -p "${HF_HOME}"

if [[ -z "${GRPO_ENV:-}" ]]; then
  if grep -qiE '^[^#]*name:[^#]*(gemma|qwen3\.[0-9]|a3b|a4b|moe)' "${CONFIG}"; then GRPO_ENV=moe; else GRPO_ENV=qwen; fi
fi
export GRPO_ENV

ENV_ARGS=()
for var in HF_TOKEN WANDB_API_KEY $(compgen -e | grep '^GRPO_' || true); do
  [[ -n "${!var:-}" ]] && ENV_ARGS+=(-e "${var}")  # by name, so secrets stay out of the process list
done
GPU_ARG=all
[[ -n "${GPUS:-}" ]] && GPU_ARG="\"device=${GPUS}\""
TTY=(); [[ -t 1 ]] && TTY=(-t)

# The container runs as root; hand files it creates back to the caller.
exec docker run --rm "${TTY[@]}" --gpus "${GPU_ARG}" --ipc=host --shm-size=16g \
  -v "${PWD}:/workspace" -w /workspace -v "${HF_HOME}:/cache" -e HF_HOME=/cache \
  -e RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 -e PYTORCH_ALLOC_CONF=expandable_segments:True \
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_cache -e TRITON_CACHE_DIR=/tmp/triton_cache \
  "${ENV_ARGS[@]}" "${IMAGE}" bash -c '
    owner=$1; shift; touch /tmp/start
    grpo-lib "$@"; code=$?
    find /workspace -xdev -newer /tmp/start -uid 0 -exec chown "$owner" {} + 2>/dev/null
    exit $code' _ "$(id -u):$(id -g)" "${COMMAND}" --config "${CONFIG}" "$@"
