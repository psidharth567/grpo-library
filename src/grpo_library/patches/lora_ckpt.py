"""LoRA-only checkpoints for the verl FSDP checkpoint manager.

``FSDPCheckpointManager.save_checkpoint`` writes ``self.model.state_dict()``
per rank, i.e. the full sharded model including the frozen base (~6 GB/rank
for Gemma4-26B, ~50 GB per save, plus a large host/device spike). With LoRA
only the adapter tensors change, so we:

1. filter the per-rank sharded model state dict to trainable adapter keys
   (``lora_*`` factors and PEFT ``modules_to_save`` copies) before
   ``torch.save`` (optimizer/extra untouched);
2. make ``load_checkpoint`` tolerant of missing *base* keys so those
   checkpoints resume - the base comes from ``model.path`` anyway. Missing
   adapter keys or unexpected keys still raise (a mismatched checkpoint must not
   silently resume from the adapter init);
3. make the PEFT adapter that verl's worker ``save_checkpoint`` already exports
   to ``<ckpt>/lora_adapter`` readable by the host user (it is written by root
   with mode 0600).

Only active when the wrapped model is a PEFT model. Disable with
``GRPO_LORA_ONLY_CKPT=0``.
"""

from __future__ import annotations

import contextlib
import logging
import os
from functools import update_wrapper

logger = logging.getLogger(__name__)

_INSTALLED = False
_LORA_MARKERS = ("lora_", "modules_to_save")


def _enabled() -> bool:
    return os.environ.get("GRPO_LORA_ONLY_CKPT", "1").lower().strip() not in ("0", "false", "no")


def _is_lora_key(key: str) -> bool:
    return any(marker in key for marker in _LORA_MARKERS)


def _unwrap(model):
    return getattr(model, "_fsdp_wrapped_module", model)


def _is_peft(model) -> bool:
    return hasattr(_unwrap(model), "peft_config")


@contextlib.contextmanager
def _filtered_state_dict(model):
    """Shadow ``model.state_dict`` on the instance so the manager saves LoRA keys only."""
    orig = model.state_dict

    def filtered(*args, **kwargs):
        full = orig(*args, **kwargs)
        kept = type(full)((k, v) for k, v in full.items() if _is_lora_key(k))
        print(f"[grpo] lora_ckpt: saving {len(kept)}/{len(full)} adapter tensors", flush=True)
        return kept

    model.state_dict = filtered
    try:
        yield
    finally:
        try:
            del model.state_dict
        except AttributeError:
            model.state_dict = orig


def _check_lora_only_load(result) -> None:
    """Accept a ``strict=False`` load only if everything missing is frozen base weight."""
    missing = [k for k in result.missing_keys if _is_lora_key(k)]
    unexpected = list(result.unexpected_keys)
    if missing or unexpected:
        raise RuntimeError(
            "lora_ckpt: checkpoint does not match the LoRA model "
            f"({len(missing)} missing adapter keys, {len(unexpected)} unexpected keys); "
            f"missing adapter: {missing[:5]}, unexpected: {unexpected[:5]}"
        )


@contextlib.contextmanager
def _lenient_load(model):
    orig = model.load_state_dict

    def lenient(state_dict, *args, **kwargs):
        kwargs["strict"] = False
        result = orig(state_dict, *args, **kwargs)
        _check_lora_only_load(result)
        return result

    model.load_state_dict = lenient
    try:
        yield
    finally:
        try:
            del model.load_state_dict
        except AttributeError:
            model.load_state_dict = orig


def _patch_adapter_export_permissions() -> None:
    """verl's worker ``save_checkpoint`` already exports ``<ckpt>/lora_adapter``
    (layered summon + ``safetensors.save_file`` on rank 0). Workers run as root
    in the container and safetensors writes 0600, so the host user who launched
    the run cannot read the exported adapter; make it 0644."""
    from verl.workers import fsdp_workers

    orig = getattr(fsdp_workers, "save_file", None)
    if orig is None or getattr(orig, "_grpo_chmod", False):
        return

    def save_file(tensors, filename, *args, **kwargs):
        result = orig(tensors, filename, *args, **kwargs)
        try:
            os.chmod(filename, 0o644)
        except OSError:
            pass
        return result

    save_file._grpo_chmod = True  # type: ignore[attr-defined]
    fsdp_workers.save_file = save_file


def install_lora_only_checkpoint() -> None:
    global _INSTALLED
    if _INSTALLED or not _enabled():
        return
    from verl.utils.checkpoint import fsdp_checkpoint_manager as mod

    cls = mod.FSDPCheckpointManager
    orig_save = cls.save_checkpoint
    orig_load = cls.load_checkpoint

    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        kwargs = {
            "hdfs_path": hdfs_path,
            "global_step": global_step,
            "max_ckpt_to_keep": max_ckpt_to_keep,
        }
        if not _is_peft(self.model):
            return orig_save(self, local_path, **kwargs)
        with _filtered_state_dict(self.model):
            return orig_save(self, local_path, **kwargs)

    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        if not _is_peft(self.model):
            return orig_load(
                self, local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
            )
        with _lenient_load(self.model):
            return orig_load(
                self, local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
            )

    update_wrapper(save_checkpoint, orig_save)
    update_wrapper(load_checkpoint, orig_load)
    cls.save_checkpoint = save_checkpoint
    cls.load_checkpoint = load_checkpoint
    try:
        _patch_adapter_export_permissions()
    except ImportError:
        pass
    _INSTALLED = True
    print("[grpo] lora_ckpt: LoRA-only checkpoint save/load installed", flush=True)
