"""Patches verl FSDP helpers for newer transformers models."""

from __future__ import annotations

import sys
from typing import Any


def _normalize_layer_classes(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    if isinstance(value, set):
        return sorted(value)
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _apply_skip_lora_ref_patch() -> None:
    """Skip loading a second FSDP ref model when LoRA ref_in_actor is active."""
    from functools import update_wrapper

    import verl.workers.fsdp_workers as fsdp_workers

    if getattr(fsdp_workers, "_grpo_skip_lora_ref", False):
        return

    worker_cls = fsdp_workers.ActorRolloutRefWorker
    orig_init_model = worker_cls.init_model

    def patched_init_model(self, *args, **kwargs):
        skip_ref = self._is_ref and self._is_lora and (self._is_actor or self._is_rollout)
        if skip_ref:
            self._is_ref = False
            if self.rank == 0:
                print(
                    "grpo_library: skipping redundant ref FSDP init "
                    "(ref_in_actor uses actor base weights without LoRA)"
                )
        try:
            return orig_init_model(self, *args, **kwargs)
        finally:
            if skip_ref:
                self._is_ref = True

    update_wrapper(patched_init_model, orig_init_model)
    worker_cls.init_model = patched_init_model
    fsdp_workers._grpo_skip_lora_ref = True


def _apply_language_model_only_patch() -> None:
    """Force AutoModelForCausalLM when override_config.language_model_only is set."""
    import verl.workers.fsdp_workers as fsdp_workers

    if getattr(fsdp_workers, "_grpo_language_model_only_patched", False):
        return

    worker_cls = fsdp_workers.ActorRolloutRefWorker
    orig_build = worker_cls._build_model_optimizer

    def patched_build(
        self,
        model_path,
        fsdp_config,
        optim_config,
        override_model_config,
        use_remove_padding=False,
        use_fused_kernels=False,
        enable_gradient_checkpointing=False,
        trust_remote_code=False,
        use_liger=False,
        role="actor",
        enable_activation_offload=False,
        use_prefix_grouper=False,
        use_tiled_mlp=False,
        tiled_mlp_shards=4,
    ):
        lm_only = bool(
            isinstance(override_model_config, dict)
            and override_model_config.get("language_model_only")
        )
        if not lm_only:
            return orig_build(
                self,
                model_path,
                fsdp_config,
                optim_config,
                override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                enable_gradient_checkpointing=enable_gradient_checkpointing,
                trust_remote_code=trust_remote_code,
                use_liger=use_liger,
                role=role,
                enable_activation_offload=enable_activation_offload,
                use_prefix_grouper=use_prefix_grouper,
                use_tiled_mlp=use_tiled_mlp,
                tiled_mlp_shards=tiled_mlp_shards,
            )

        class _EmptyModelMapping:
            def keys(self):
                return ()

        try:
            from transformers import AutoModelForImageTextToText
        except ImportError:
            AutoModelForImageTextToText = None

        saved_mapping = None
        if AutoModelForImageTextToText is not None:
            saved_mapping = AutoModelForImageTextToText._model_mapping
            AutoModelForImageTextToText._model_mapping = _EmptyModelMapping()

        try:
            return orig_build(
                self,
                model_path,
                fsdp_config,
                optim_config,
                override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                enable_gradient_checkpointing=enable_gradient_checkpointing,
                trust_remote_code=trust_remote_code,
                use_liger=use_liger,
                role=role,
                enable_activation_offload=enable_activation_offload,
                use_prefix_grouper=use_prefix_grouper,
                use_tiled_mlp=use_tiled_mlp,
                tiled_mlp_shards=tiled_mlp_shards,
            )
        finally:
            if AutoModelForImageTextToText is not None and saved_mapping is not None:
                AutoModelForImageTextToText._model_mapping = saved_mapping

    from functools import update_wrapper

    update_wrapper(patched_build, orig_build)
    worker_cls._build_model_optimizer = patched_build
    fsdp_workers._grpo_language_model_only_patched = True


def _apply_sglang_language_model_only_patch() -> None:
    """Pass language_model_only through SGLang json_model_override_args."""
    import json

    from verl.workers.rollout.sglang_rollout.async_sglang_server import SGLangHttpServer

    if getattr(SGLangHttpServer, "_grpo_language_model_only_patched", False):
        return

    orig_launch = SGLangHttpServer.launch_server

    async def launch_server(self, master_address: str = None, master_port: int = None):
        override = getattr(self.model_config, "override_config", None) or {}
        lm_only = override.get("language_model_only") if hasattr(override, "get") else False
        if not lm_only:
            return await orig_launch(self, master_address=master_address, master_port=master_port)

        engine_kwargs = dict(getattr(self.config, "engine_kwargs", None) or {})
        sglang_ek = dict(engine_kwargs.get("sglang") or {})
        merged = {"language_model_only": True}
        raw = sglang_ek.get("json_model_override_args")
        if raw:
            try:
                merged.update(json.loads(raw) if isinstance(raw, str) else dict(raw))
            except Exception:
                pass
        sglang_ek["json_model_override_args"] = json.dumps(merged)
        engine_kwargs["sglang"] = sglang_ek

        orig_get = self.config.get

        def patched_get(key: str, default=None):
            if key == "engine_kwargs":
                return engine_kwargs
            return orig_get(key, default)

        self.config.get = patched_get
        try:
            return await orig_launch(self, master_address=master_address, master_port=master_port)
        finally:
            if "get" in self.config.__dict__:
                del self.config.__dict__["get"]

    from functools import update_wrapper

    update_wrapper(launch_server, orig_launch)
    SGLangHttpServer.launch_server = launch_server
    SGLangHttpServer._grpo_language_model_only_patched = True


def _apply_fsdp_diag_patch() -> None:
    """GRPO_FSDP_DIAG=1: on FSDP flatten failure, log the offending unit's
    module class + per-dtype param names. Fail-path only; zero happy-path risk.
    """
    import os

    if os.environ.get("GRPO_FSDP_DIAG") != "1":
        return
    from torch.distributed.fsdp import _init_utils as _iu

    if getattr(_iu, "_grpo_diag", False):
        return
    orig = _iu._init_param_handle_from_params

    def wrapped(state, managed_params, fully_sharded_module):
        try:
            return orig(state, managed_params, fully_sharded_module)
        except ValueError:
            try:
                hist: dict[str, list[str]] = {}
                for _n, _p in fully_sharded_module.named_parameters():
                    hist.setdefault(f"{_p.dtype}:rg={_p.requires_grad}", []).append(_n)
                print(
                    f"[fsdp_diag] unit={type(fully_sharded_module).__name__} "
                    + str({k: len(v) for k, v in hist.items()}),
                    flush=True,
                )
                for _k, _v in hist.items():
                    for _n in _v[:12]:
                        print(f"[fsdp_diag] {_k} {_n}", flush=True)
            except Exception as _e:
                print(f"[fsdp_diag] histogram failed: {_e!r}", flush=True)
            raise

    _iu._init_param_handle_from_params = wrapped
    _iu._grpo_diag = True


def _class_swap_ok(fsdp_cls: type, cls: type) -> bool:
    """Would ``fully_shard``'s ``module.__class__ = type("FSDP<cls>", (fsdp_cls, cls))`` work?

    Probed on a bare ``object.__new__(cls)`` instance (nn.Module keeps no C-level
    state), so nothing real is touched and torch's ``cls_to_fsdp_cls`` cache is not
    populated.
    """
    try:
        probe = type(f"FSDP{cls.__name__}", (fsdp_cls, cls), {})
        obj = object.__new__(cls)
        object.__setattr__(obj, "__class__", probe)
        return True
    except Exception:
        return False


def _apply_fsdp2_peft_class_swap_patch(fsdp_utils: Any) -> None:
    """FSDP2 + PEFT: fix ``__class__ assignment: 'FSDPLinear' object layout differs from 'Linear'``.

    verl's ``maybe_patch_fsdp_module`` swaps torch's ``FSDPModule`` for
    ``class FSDPModuleABC(ABC, FSDPModule)`` whenever the module is an ``ABC``
    (verl #3072, for transformers' ``GenericForTokenClassification``). PEFT tuner
    layers are ``ABC`` too (``lora.Linear -> nn.Module, LoraLayer, BaseTunerLayer,
    ABC``), but for them the ``ABC``-first base makes CPython reject the class
    assignment, while torch's plain ``FSDPModule`` works. ``apply_fsdp2`` wraps
    ``lm_head`` / ``embed_tokens`` by name, so any FSDP2 run with a LoRA (or
    ``modules_to_save``) there dies inside ``fully_shard``.

    Fix: keep verl's choice whenever it works (so nothing that runs today
    changes); only when verl's ABC class cannot be assigned and the plain
    ``FSDPModule`` can, fall back to the plain one for that ``fully_shard`` call.
    """
    fully_shard_module = getattr(fsdp_utils, "fully_shard_module", None)
    orig_ctx = getattr(fsdp_utils, "maybe_patch_fsdp_module", None)
    if fully_shard_module is None or orig_ctx is None or getattr(orig_ctx, "_grpo_peft_fix", False):
        return

    from contextlib import contextmanager

    @contextmanager
    def maybe_patch_fsdp_module(model):
        base_cls = fully_shard_module.FSDPModule
        with orig_ctx(model):
            chosen = fully_shard_module.FSDPModule
            cls = type(model)
            if (
                chosen is not base_cls
                and not _class_swap_ok(chosen, cls)
                and _class_swap_ok(base_cls, cls)
            ):
                if cls not in _PEFT_SWAP_LOGGED:
                    _PEFT_SWAP_LOGGED.add(cls)
                    print(
                        f"grpo_library: fully_shard({cls.__module__}.{cls.__qualname__}) uses plain "
                        "FSDPModule (verl's ABC variant has an incompatible layout)",
                        flush=True,
                    )
                fully_shard_module.FSDPModule = base_cls
            yield  # verl's context restores FSDPModule on exit

    maybe_patch_fsdp_module._grpo_peft_fix = True  # type: ignore[attr-defined]
    fsdp_utils.maybe_patch_fsdp_module = maybe_patch_fsdp_module


def _outermost_only(modules: list[Any]) -> list[Any]:
    """Drop every module that is a descendant of another module in ``modules`` (order kept)."""
    selected = {id(m) for m in modules}
    nested: set[int] = set()
    for m in modules:
        for child in m.modules():
            if child is not m and id(child) in selected:
                nested.add(id(child))
    return [m for m in modules if id(m) not in nested]


def _apply_fsdp2_nested_target_patch(fsdp_utils: Any) -> None:
    """FSDP2 + PEFT embed LoRA: never ``fully_shard`` a child after its parent.

    ``_select_fsdp2_wrap_targets`` picks ``embed_tokens`` by name (a PEFT
    ``lora.Embedding`` / ``ModulesToSaveWrapper``) *and* its ``base_layer`` by
    ``isinstance(nn.Embedding)``, parent first. ``fully_shard(parent)`` already
    turns the child's weight into a DTensor, so ``fully_shard(child)`` then fails
    (``Invalid mesh_dim_names ('fsdp', 'fsdp')``). Keep only the outermost of
    nested targets: the PEFT wrapper becomes one unit holding base + adapter, like
    ``lm_head``. Target lists without nesting (everything that works today) are
    returned unchanged.
    """
    orig = getattr(fsdp_utils, "_select_fsdp2_wrap_targets", None)
    if orig is None or getattr(orig, "_grpo_peft_fix", False):
        return

    def _select_fsdp2_wrap_targets(model, fsdp_transformer_layer_cls_to_wrap):
        modules = orig(model, fsdp_transformer_layer_cls_to_wrap)
        kept = _outermost_only(modules)
        if len(kept) != len(modules):
            dropped = sorted({type(m).__name__ for m in modules if all(m is not k for k in kept)})
            print(
                f"grpo_library: FSDP2 wrap targets: dropped {len(modules) - len(kept)} module(s) "
                f"nested in another target ({', '.join(dropped)})",
                flush=True,
            )
        return kept

    _select_fsdp2_wrap_targets._grpo_peft_fix = True  # type: ignore[attr-defined]
    fsdp_utils._select_fsdp2_wrap_targets = _select_fsdp2_wrap_targets


_PEFT_SWAP_LOGGED: set[type] = set()


def apply_fsdp_patches() -> None:
    """Normalize transformers FSDP2 inputs for models that use set _no_split_modules."""
    import verl.utils.fsdp_utils as fsdp_utils

    if getattr(fsdp_utils, "_grpo_patched", False):
        return

    _apply_fsdp2_peft_class_swap_patch(fsdp_utils)
    _apply_fsdp2_nested_target_patch(fsdp_utils)
    _apply_fsdp_diag_patch()
    _apply_skip_lora_ref_patch()
    _apply_language_model_only_patch()
    _apply_sglang_language_model_only_patch()

    orig_apply_fsdp2 = fsdp_utils.apply_fsdp2

    def apply_fsdp2(model, fsdp_kwargs, config):
        no_split = getattr(model, "_no_split_modules", None)
        if isinstance(no_split, set):
            model._no_split_modules = sorted(no_split)

        wrap_policy = None
        if hasattr(config, "get"):
            wrap_policy = config.get("wrap_policy", {})
        elif hasattr(config, "wrap_policy"):
            wrap_policy = config.wrap_policy

        if isinstance(wrap_policy, dict):
            to_wrap = wrap_policy.get("transformer_layer_cls_to_wrap")
            normalized = _normalize_layer_classes(to_wrap)
            if normalized is not None:
                wrap_policy["transformer_layer_cls_to_wrap"] = normalized

        return orig_apply_fsdp2(model, fsdp_kwargs, config)

    fsdp_utils.apply_fsdp2 = apply_fsdp2
    fsdp_workers = sys.modules.get("verl.workers.fsdp_workers")
    if fsdp_workers is not None:
        fsdp_workers.apply_fsdp2 = apply_fsdp2
    fsdp_utils._grpo_patched = True
