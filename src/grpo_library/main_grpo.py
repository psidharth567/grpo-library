"""GRPO training entry — verl main_ppo with Ray CPU cap and worker patches."""

from __future__ import annotations

import os
from pathlib import Path

from grpo_library.gemma_env import apply_gemma_pythonpath, gemma_ray_env_vars
from grpo_library.patches.apply import apply_all_patches
from grpo_library.patches.gemma4_fast_sync import install_verl_gemma4_fast_sync

apply_all_patches()
apply_gemma_pythonpath()
install_verl_gemma4_fast_sync()

import hydra
import ray
import verl.trainer
from omegaconf import OmegaConf
from verl.experimental.reward_loop import migrate_legacy_reward_impl
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.trainer.main_ppo import run_ppo
from verl.utils.device import auto_set_device

VERL_CONFIG_DIR = str(Path(verl.trainer.__file__).resolve().parent / "config")


# Multi-node: never ship these from the driver in runtime_env (it overrides what each node's
# `ray start` container has). LD_LIBRARY_PATH depends on the node's driver (the entrypoint drops
# /usr/local/cuda/compat on R570+); NCCL_*/GLOO_* networking may legitimately differ per node.
_NODE_LOCAL_ENV = ("LD_LIBRARY_PATH",)
_NODE_LOCAL_PREFIXES = ("NCCL_", "GLOO_", "UCX_")


def _cluster_address(config, ray_init_kwargs) -> str | None:
    """Ray address to join, or None for the single-node default (start a local Ray).

    ray_kwargs.ray_init.address or RAY_ADDRESS wins; trainer.nnodes > 1 without one means
    "auto" (the `ray start --head` running in this container). Single node: None.
    """
    address = ray_init_kwargs.get("address") or os.environ.get("RAY_ADDRESS")
    if address:
        return str(address)
    try:
        nnodes = int(config.trainer.get("nnodes", 1) or 1)
    except Exception:
        nnodes = 1
    return "auto" if nnodes > 1 else None


def _init_ray_with_grpo_defaults(config) -> None:
    if ray.is_initialized():
        return

    os.environ.pop("ROCR_VISIBLE_DEVICES", None)
    os.environ.pop("HIP_VISIBLE_DEVICES", None)

    default_runtime_env = get_ppo_ray_runtime_env()
    ray_init_kwargs = config.ray_kwargs.get("ray_init", {})
    runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})

    if config.transfer_queue.enable:
        runtime_env_vars = runtime_env_kwargs.get("env_vars", {})
        runtime_env_vars["TRANSFER_QUEUE_ENABLE"] = "1"
        runtime_env_kwargs["env_vars"] = runtime_env_vars

    runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
    merged_runtime = OmegaConf.to_container(runtime_env, resolve=True)
    if isinstance(merged_runtime, dict):
        merged_runtime["worker_process_setup_hook"] = (
            "grpo_library.worker_setup.apply_worker_patches"
        )
        env_vars = dict(merged_runtime.get("env_vars") or {})
        for key, value in gemma_ray_env_vars().items():
            env_vars.setdefault(key, value)
        # Passthrough for worker-side debug/tuning knobs (Ray workers do not
        # inherit the container environment; only runtime_env env_vars).
        # All GRPO_* switches (kill switches such as GRPO_GROUPED_EXPERT_LORA,
        # GRPO_LORA_ONLY_CKPT, GRPO_SGLANG_MEMORY_SAVER are read worker-side)
        # plus the file-logger path read by the TaskRunner.
        for _key, _val in os.environ.items():
            if _val and (_key.startswith("GRPO_") or _key == "VERL_FILE_LOGGER_PATH"):
                env_vars[_key] = _val
        merged_runtime["env_vars"] = env_vars
        runtime_env = OmegaConf.create(merged_runtime)

    ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
    address = _cluster_address(config, ray_init_kwargs)
    if address:
        # Multi-node: join the Ray cluster started by `ray start` on every node
        # (benchmarks/run_multinode_bench.sh). Ray rejects num_cpus/num_gpus when
        # connecting to an existing cluster; per-node resources come from `ray start`.
        ray_init_kwargs.pop("num_cpus", None)
        ray_init_kwargs.pop("num_gpus", None)
        ray_init_kwargs["address"] = address
        env_vars = dict(OmegaConf.to_container(ray_init_kwargs.runtime_env).get("env_vars") or {})
        for _key in list(env_vars):
            if _key in _NODE_LOCAL_ENV or _key.startswith(_NODE_LOCAL_PREFIXES):
                env_vars.pop(_key)
        ray_init_kwargs.runtime_env.env_vars = env_vars
    elif ray_init_kwargs.get("num_cpus") is None:
        ray_init_kwargs["num_cpus"] = int(os.environ.get("RAY_NUM_CPUS", "32"))

    print(f"ray init kwargs: {ray_init_kwargs}", flush=True)
    ray.init(**OmegaConf.to_container(ray_init_kwargs))


def _cleanup_shm() -> None:
    import shutil

    for d in ("/dev/shm/verl-cache", "/dev/shm/verl_cache"):
        try:
            if Path(d).exists():
                shutil.rmtree(d, ignore_errors=True)
        except Exception:
            pass


@hydra.main(config_path=VERL_CONFIG_DIR, config_name="ppo_trainer", version_base=None)
def main(config):
    auto_set_device(config)
    config = migrate_legacy_reward_impl(config)
    _init_ray_with_grpo_defaults(config)
    try:
        run_ppo(config)
    except RuntimeError as e:
        # DataLoader worker Killed during shutdown is benign after training completed
        msg = str(e)
        if "DataLoader worker" in msg and "Killed" in msg:
            import warnings

            warnings.warn(f"Suppressed benign DataLoader shutdown error: {e}")
            _cleanup_shm()
            return
        raise
    finally:
        _cleanup_shm()
        try:
            if ray.is_initialized():
                ray.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
