"""Keep dynamic-batch micro-batch counts identical across FSDP ranks.

``DataParallelPPOActor.compute_log_prob`` / ``update_policy`` (and the critic)
call ``prepare_dynamic_batch(data, max_token_len=...)`` without a ``dp_group``.
The vendored ``rearrange_micro_batches`` only all-reduces the micro-batch count
when ``dp_group is not None``, so each rank derives
``ceil(local_tokens / max_token_len)`` on its own. With ``use_dynamic_bsz``
(our default) and realistic batches one rank regularly gets one more
micro-batch than its peers; its extra FSDP forward then waits forever on an
all-gather nobody else joins (observed: Qwen3.5-35B EP8, 256 rollouts, rank 0
stuck in ``compute_ref_log_prob`` at 100% GPU while ranks 1-7 were idle).

Fix: default ``dp_group`` to the world group whenever torch.distributed is
initialized. MAX over the world is also correct with Ulysses SP (ranks of one
SP group hold identical data, so they already agree). Disable with
``GRPO_DYNAMIC_BSZ_SYNC=0``.
"""

from __future__ import annotations

import functools
import os

_INSTALLED = False


def _enabled() -> bool:
    return os.environ.get("GRPO_DYNAMIC_BSZ_SYNC", "1").lower().strip() not in ("0", "false", "no")


def install_dynamic_bsz_sync() -> None:
    global _INSTALLED
    if _INSTALLED or not _enabled():
        return
    try:
        import torch.distributed as dist
        from verl.utils import seqlen_balancing as sb
    except ImportError:
        return

    orig = sb.rearrange_micro_batches

    @functools.wraps(orig)
    def rearrange_micro_batches(batch, max_token_len, dp_group=None, *args, **kwargs):
        if (
            dp_group is None
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            dp_group = dist.group.WORLD
            if not getattr(rearrange_micro_batches, "_logged", False):
                rearrange_micro_batches._logged = True
                print(
                    "[grpo] dynamic_bsz_sync: syncing micro-batch count over the world group",
                    flush=True,
                )
        return orig(batch, max_token_len, dp_group, *args, **kwargs)

    # prepare_dynamic_batch looks the function up as a module global. Installed
    # from the Ray worker setup hook, i.e. before dp_actor/dp_critic are imported.
    sb.rearrange_micro_batches = rearrange_micro_batches
    _INSTALLED = True
