# Multi-node training

`benchmarks/run_multinode_bench.sh` starts one container per node, joins them into a Ray cluster and
runs one config with `distributed.nnodes` set to the number of nodes.

```bash
NODES="node-a node-b" DATA_ROOT=/shared/grpo STEPS=20 \
  benchmarks/run_multinode_bench.sh my-run configs/examples/qwen3-8b-ep8-verify.yaml qwen
```

`DATA_ROOT` must be storage that every node sees, and the image must exist on every node. The
script's header lists all options.

- FSDP shards over all GPUs. A rollout engine never spans nodes, so `tensor_parallel_size` is at
  most the number of GPUs per node.
- Network variables (`NCCL_*`, `GLOO_*`) and `LD_LIBRARY_PATH` stay per node and are not shipped to
  Ray workers. Shipping them broke CUDA between nodes with different driver versions.
- The script is not a scheduler. It doesn't restart failed nodes.

## Status

Tested on 2 nodes with 8 H100s each, for Qwen3-8B and Qwen3.5-35B-A3B, including resuming from a
checkpoint. Scaling was not measured.
