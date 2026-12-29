#!/usr/bin/env bash
# Create a patched copy of SGLang with LoRA support for MoE, Gemma 4 and Qwen3.5 models.
#
# Usage:  scripts/setup_sglang_patched.sh [destination]      (default: .deps/sglang-patched)
#
# The installed SGLang is copied, not changed: dense models keep using the stock package.
# Env:  PYTHON      interpreter with sglang installed (default: python)
#       SGLANG_SRC  sglang package directory to copy (default: the one PYTHON has installed)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCH="${PATCH:-${ROOT}/docker/sglang-moe-lora.patch}"
DEST="${1:-${ROOT}/.deps/sglang-patched}"
VERSION=0.5.12.post1

if [[ -z "${SGLANG_SRC:-}" ]]; then
  SGLANG_SRC="$("${PYTHON:-python}" - "${VERSION}" <<'PY'
import importlib.metadata, sys
want, have = sys.argv[1], importlib.metadata.version("sglang")
if have != want:
    raise SystemExit(f"error: the patch is for sglang {want}, but {have} is installed")
print(importlib.metadata.distribution("sglang").locate_file("sglang"))
PY
)"
fi

TMP="${DEST}.tmp"
rm -rf "${TMP}"
mkdir -p "${TMP}/python"
cp -r "${SGLANG_SRC}" "${TMP}/python/sglang"
find "${TMP}" -name __pycache__ -type d -prune -exec rm -rf {} +
patch --directory="${TMP}/python" --strip=1 --fuzz=0 --no-backup-if-mismatch --quiet < "${PATCH}"
rm -rf "${DEST}"
mv "${TMP}" "${DEST}"
echo "patched SGLang ${VERSION} in ${DEST}"
