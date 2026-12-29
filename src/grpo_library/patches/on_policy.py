"""Skip the redundant old_log_prob forward pass when training is on-policy.

verl's ``DataParallelPPOActor.update_policy`` already detects
``len(mini_batches) == 1 and ppo_epochs == 1`` and overwrites
``old_log_probs`` with ``log_prob.detach()``. In that regime (every production
config here: train_batch_size <= ppo_mini_batch_size), the separate
``_compute_old_log_prob`` forward in ``RayPPOTrainer.fit`` is discarded except
for the ``actor/entropy`` metric, which is logged as NaN while the skip is
active (set ``GRPO_SKIP_OLD_LOGPROB=0`` to measure it). Measured at ~10% of a warm
step on Gemma4-26B EP8.

Installed in every Ray worker (``worker_setup``; ``fit`` runs in the TaskRunner
actor). Disable with ``GRPO_SKIP_OLD_LOGPROB=0``.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_INSTALLED = False


def _enabled() -> bool:
    return os.environ.get("GRPO_SKIP_OLD_LOGPROB", "1").lower().strip() not in ("0", "false", "no")


def is_on_policy(config) -> bool:
    actor = config.actor_rollout_ref.actor
    try:
        if int(actor.ppo_epochs) != 1:
            return False
        if int(actor.ppo_mini_batch_size) < int(config.data.train_batch_size):
            return False
        filter_groups = config.algorithm.get("filter_groups", None)
        if filter_groups is not None and bool(filter_groups.get("enable", False)):
            return False
        # apply_kl_penalty reads old_log_probs (vs ref) for the reward KL.
        if bool(config.algorithm.get("use_kl_in_reward", False)):
            return False
        corr = config.algorithm.get("rollout_correction", None)
        if corr is not None:
            if bool(corr.get("bypass_mode", False)):
                return False  # bypass mode already skips the pass
            if corr.get("rollout_is", None) or corr.get("rollout_rs", None):
                return False  # IS weights / rejection sampling use old_log_probs
    except Exception:
        # Safety net for an optional speedup: an unexpected verl config layout
        # must fall back to the stock old_log_prob pass, never crash training.
        logger.warning("on_policy: cannot read trainer config; not skipping", exc_info=True)
        return False
    return True


def install_on_policy_skip() -> None:
    global _INSTALLED
    if _INSTALLED or not _enabled():
        return
    import torch
    from verl import DataProto
    from verl.trainer.ppo import ray_trainer

    orig = ray_trainer.RayPPOTrainer._compute_old_log_prob

    def patched(self, batch):
        # rollout_log_probs present -> debug/correction metrics compare against old_log_probs.
        if not is_on_policy(self.config) or "rollout_log_probs" in batch.batch:
            return orig(self, batch)
        if not getattr(self, "_grpo_logged_skip", False):
            print(
                "grpo_library: on-policy (single mini-batch, ppo_epochs=1); "
                "skipping old_log_prob recompute (actor uses log_prob.detach())",
                flush=True,
            )
            self._grpo_logged_skip = True
        responses = batch.batch["responses"]
        placeholder = torch.zeros(responses.shape, dtype=torch.float32, device=responses.device)
        # Entropy is not recomputed: fit() logs actor/entropy from this tensor, so
        # make it NaN ("not measured") rather than a misleading 0. Computing it in
        # the update pass instead (actor.calculate_entropy=True) adds a second
        # [tokens, vocab] softmax to the autograd graph and OOMs Gemma4 (262k vocab).
        entropys = torch.full_like(placeholder, float("nan"))
        out = DataProto.from_dict(tensors={"old_log_probs": placeholder, "entropys": entropys})
        return out, 0.0

    ray_trainer.RayPPOTrainer._compute_old_log_prob = patched
    _INSTALLED = True
    logger.info("on_policy: old_log_prob skip installed")
