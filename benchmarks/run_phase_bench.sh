#!/usr/bin/env bash
# Real per-phase GRPO benchmark: runs one config in the production image and
# parses verl's per-step `timing_s/*` + memory metrics into JSON.
#
# Usage (on a GPU node):
#   benchmarks/run_phase_bench.sh <name> <config.yaml> [moe|qwen] [extra docker args...]
# Env:
#   IMG     image tag            (default grpo-library:latest)
#   REPO    grpo-library to mount over /opt/toolkit/grpo-library (default: this checkout)
#   DATA_ROOT    host dir mounted at the same path in the container; must hold OUT and HF_HOME
#                (shared storage for multi-node). Default: parent of this checkout
#   HF_HOME      Hugging Face cache (default: $DATA_ROOT/hf-cache)
#   OUT          results root (default: $DATA_ROOT/bench-results)
#   STEPS   override training.max_steps (and total_epochs, so the tiny smoke set can reach it)
#   RESUME_FROM  copy this checkpoint dir (global_step_*/latest_checkpointed_iteration.txt) in first
# The config is copied with output_dir/cache_dir rewritten under $OUT/<name>, so
# concurrent runs never share checkpoints (the stale-checkpoint "0 steps" trap).
set -euo pipefail

NAME="$1"; CONFIG="$2"; GRPO_ENV_ARG="${3:-moe}"; shift 3 || shift $#
EXTRA=("$@")
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="${REPO:-${HERE}}"
IMG="${IMG:-grpo-library:latest}"
DATA_ROOT="${DATA_ROOT:-$(cd "${REPO}/.." && pwd)}"
OUT="${OUT:-${DATA_ROOT}/bench-results}"
HF_HOME="${HF_HOME:-${DATA_ROOT}/hf-cache}"
RUN_DIR="${OUT}/${NAME}"
PY=/usr/bin/python3

rm -rf "${RUN_DIR}" 2>/dev/null || docker run --rm -v ${DATA_ROOT}:${DATA_ROOT} --entrypoint rm "${IMG}" -rf "${RUN_DIR}"
mkdir -p "${RUN_DIR}" "${HF_HOME}"
export HF_HOME
CFG_OUT="${RUN_DIR}/config.yaml"
"${PY}" - "${CONFIG}" "${CFG_OUT}" "${RUN_DIR}" "${STEPS:-}" <<'PY'
import os, re, sys
src, dst, run_dir, steps = sys.argv[1:5]
text = open(src).read()
text = re.sub(r"(?m)^(\s*)output_dir:.*$", rf"\1output_dir: {run_dir}/ckpt", text)
text = re.sub(r"(?m)^(\s*)cache_dir: (.*prepared.*)$", rf"\1cache_dir: {run_dir}/prepared", text)
text = re.sub(r"(?m)^(\s*)cache_dir: .*huggingface.*$", rf"\1cache_dir: {os.environ['HF_HOME']}", text)
text = re.sub(r"(?m)^run_name:.*$", f"run_name: {run_dir.rstrip('/').split('/')[-1]}", text)
if steps:
    text = re.sub(r"(?m)^(\s*)max_steps:.*$", rf"\1max_steps: {steps}", text)
    text = re.sub(r"(?m)^(\s*)total_epochs:.*$", rf"\1total_epochs: {steps}", text)
open(dst, "w").write(text)
PY

if [[ -n "${RESUME_FROM:-}" ]]; then
  mkdir -p "${RUN_DIR}/ckpt" && cp -r "${RESUME_FROM}"/global_step_* "${RESUME_FROM}"/latest_checkpointed_iteration.txt "${RUN_DIR}/ckpt/"
fi
LOG="${RUN_DIR}/train.log"
echo "=== ${NAME} node=$(hostname) img=${IMG} repo=${REPO} env=${GRPO_ENV_ARG} extra=${EXTRA[*]:-} ===" | tee "${LOG}"
set +e
docker run --gpus all --ipc=host --shm-size=16g --rm --name "bench-${NAME}" \
  -v ${DATA_ROOT}:${DATA_ROOT} \
  -v "${REPO}:/opt/toolkit/grpo-library:ro" \
  -e GRPO_ENV="${GRPO_ENV_ARG}" -e HF_HOME="${HF_HOME}" -w /opt/toolkit/grpo-library \
  -e RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 \
  -e PYTORCH_ALLOC_CONF=expandable_segments:True \
  -e GRPO_DISABLE_CUSTOM_ALL_REDUCE=1 \
  -e GRPO_UPDATE_BUCKET_MB=8192 \
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_cache \
  -e TRITON_CACHE_DIR=/tmp/triton_cache \
  "${EXTRA[@]}" \
  "${IMG}" bash -c "grpo-lib prepare-data --config ${CFG_OUT} && grpo-lib train --config ${CFG_OUT}" \
  2>&1 | awk '{ print strftime("[%H:%M:%S]"), $0; fflush() }' >> "${LOG}"
EC=${PIPESTATUS[0]}
set -e
echo "EXIT_CODE:${EC}" | tee -a "${LOG}"
"${PY}" "${HERE}/benchmarks/parse_phase_log.py" "${LOG}" | tee "${RUN_DIR}/phases.json"
exit "${EC}"
