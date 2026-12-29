"""Apply runtime patches before verl workers start."""

from __future__ import annotations

import os

from grpo_library.patches.bucketed_summon import apply_bucketed_summon_patch
from grpo_library.patches.fsdp import apply_fsdp_patches
from grpo_library.patches.layered_lora_complete import install_layered_lora_complete
from grpo_library.patches.lora import apply_lora_config_patch, lora_extra_from_env, set_lora_extra
from grpo_library.patches.perf import apply_perf_patches
from grpo_library.patches.slow_sync import apply_slow_sync_patches
from grpo_library.patches.transformers_compat import apply_transformers_compat_patches


def apply_all_patches(modules_to_save: list[str] | None = None) -> None:
    apply_perf_patches()
    apply_bucketed_summon_patch()
    install_layered_lora_complete()  # outermost; no-op if bucketed_summon installed it
    apply_slow_sync_patches()
    apply_transformers_compat_patches()
    apply_lora_config_patch()
    apply_fsdp_patches()
    extra: dict | None = None
    if modules_to_save:
        extra = {"modules_to_save": modules_to_save}
    else:
        extra = lora_extra_from_env()
    if extra:
        token = set_lora_extra(extra)
        os.environ["GRPO_LORA_PATCH_TOKEN"] = "1"
        _ = token


def install_sitecustomize() -> None:
    """Write a sitecustomize hook so Ray workers inherit patches."""
    import site
    import textwrap
    from pathlib import Path

    site_dir = Path(site.getsitepackages()[0])
    hook = site_dir / "sitecustomize.py"
    snippet = textwrap.dedent(
        """
        import os
        if os.environ.get("GRPO_APPLY_PATCHES", "1") == "1":
            try:
                from grpo_library.patches.apply import apply_all_patches
                apply_all_patches()
            except Exception:
                pass
        """
    )
    existing = hook.read_text() if hook.is_file() else ""
    if "grpo_library.patches.apply" not in existing:
        hook.write_text(existing + "\n" + snippet)
