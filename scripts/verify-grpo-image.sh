#!/usr/bin/env bash
# Verify GRPO container kernel stack (MoE + dense paths).
set -euo pipefail

GRPO_ENV="${GRPO_ENV:-moe}"
if [[ "${GRPO_ENV}" == "moe" || "${GRPO_ENV}" == "gemma" ]]; then
  PY="${PY:-/opt/venv-gemma/bin/python}"
else
  PY="${PY:-/opt/venv/bin/python}"
fi

echo "[verify-grpo] GRPO_ENV=${GRPO_ENV} python=${PY}"
"${PY}" - <<'PY'
import importlib.util as u

checks = {
    "torch": "torch",
    "triton": "triton",
    "transformers": "transformers",
    "sglang": "sglang",
    "sgl_kernel": "sgl_kernel",
    "flash_attn (FA2)": "flash_attn",
    "flash_attn_3 (FA3)": "flash_attn_3",
    "flashinfer": "flashinfer",
    "fla": "fla",
    "tilelang": "tilelang",
    "verl": "verl",
}
missing = []
for label, mod in checks.items():
    ok = u.find_spec(mod) is not None
    print(f"{'OK' if ok else 'MISSING':7s} {label}")
    if not ok:
        missing.append(label)

import torch
print(f"torch {torch.__version__} cuda {torch.version.cuda}")
if torch.cuda.is_available():
    print(f"gpus {torch.cuda.device_count()}")

# FA3 is optional on some driver stacks (cuda-compat); flashinfer required for MoE rollout.
hard_missing = [m for m in missing if m not in ("flash_attn_3 (FA3)",)]
if hard_missing:
    raise SystemExit(f"kernel check failed: {', '.join(hard_missing)}")
if "flash_attn_3 (FA3)" in missing:
    print("WARN: FA3 not importable (SDPA/FA2 fallback)")
print("grpo kernel check passed")
PY

grpo-lib --help >/dev/null
echo "grpo-lib CLI ok"
