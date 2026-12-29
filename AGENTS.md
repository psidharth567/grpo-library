# Working on grpo-library

A typed layer over a pinned verl revision: SGLang rollouts, FSDP training, LoRA.

- `src/grpo_library/config.py` defines every config field. A new field needs a default, a mapping in
  `launcher.py:build_verl_overrides`, and a test.
- `src/grpo_library/launcher.py` is the only place that produces verl overrides.
- `src/grpo_library/patches/` holds runtime patches. Each module documents the bug, the measurement
  and its `GRPO_*` off switch. Workers install them through `worker_setup.py`.
- `patches/` holds source patches for verl, applied in order by `scripts/setup_verl_patched.sh`.
- Rewards are pure functions that are safe to import in a worker.

## Rules

- Any change to a forward pass, packing or weight sync needs a run with
  `GRPO_ROLLOUT_LOG_PROBS=1` (see `docs/patches.md`).
- Quote only measured numbers, with the setup. Compare timings from one node only.
- Don't commit outputs, caches, weights or machine-specific paths.

## Checks

```bash
ruff check . && ruff format --check . && pytest
grpo-lib train --config examples/quickstart/config.yaml --dry-run
```
