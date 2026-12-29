#!/usr/bin/env bash
# Install patched verl at a pinned revision for MoE LoRA support.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEPS_DIR="${REPO_ROOT}/.deps"
VERL_DIR="${DEPS_DIR}/verl"
VENV_PYTHON="${VENV_PYTHON:-${REPO_ROOT}/.venv/bin/python}"
UV_BIN="${UV_BIN:-$(command -v uv || true)}"
if [[ -z "${UV_BIN}" && -x "${HOME}/.local/bin/uv" ]]; then
  UV_BIN="${HOME}/.local/bin/uv"
fi
if [[ ! -x "${UV_BIN}" ]]; then
  echo "ERROR: uv not found; set UV_BIN" >&2
  exit 1
fi
VERL_REVISION="${VERL_REVISION:-21188ef5d5aae60b76303c7b53066081bece08d0}"

export HF_HOME="${HF_HOME:-${REPO_ROOT}/.cache/huggingface}"

mkdir -p "${DEPS_DIR}"

if [[ ! -d "${VERL_DIR}/.git" ]]; then
  git clone https://github.com/verl-project/verl.git "${VERL_DIR}"
fi

git -C "${VERL_DIR}" fetch --quiet origin "${VERL_REVISION}"
git -C "${VERL_DIR}" checkout --quiet --detach "${VERL_REVISION}"
git -C "${VERL_DIR}" reset --quiet --hard "${VERL_REVISION}"

for patch in \
  "${REPO_ROOT}/patches/verl-all-layer-lora.patch" \
  "${REPO_ROOT}/patches/verl-fast-lora-sync.patch" \
  "${REPO_ROOT}/patches/verl-gemma4-fast-sync.patch" \
  "${REPO_ROOT}/patches/verl-skip-lora-ref.patch" \
  "${REPO_ROOT}/patches/verl-runtime-fixes.patch" \
  "${REPO_ROOT}/patches/verl-sglang-memory-saver.patch"; do
  echo "Applying $(basename "${patch}")..."
  git -C "${VERL_DIR}" apply --check "${patch}"
  git -C "${VERL_DIR}" apply "${patch}"
done

echo "Installing editable verl from ${VERL_DIR}..."
"${UV_BIN}" pip install --python "${VENV_PYTHON}" -e "${VERL_DIR}"

"${VENV_PYTHON}" -c "import verl; print('patched verl', verl.__version__)"
