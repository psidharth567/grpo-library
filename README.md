# grpo-library

Train a language model with GRPO from one YAML file, a JSONL dataset and a Python reward function.
Built on [verl](https://github.com/verl-project/verl), [SGLang](https://github.com/sgl-project/sglang)
and PyTorch FSDP, with LoRA for dense and mixture-of-experts models from 0.6B to 35B.

- **Little to write.** Data is `{"prompt": ..., "answer": ...}` per line. A reward is one function.
- **Mistakes surface before the GPUs start.** `--dry-run` checks the config, data and reward on a laptop.
- **Fast weight sync.** Only the adapter moves between trainer and engine: 3.3 s per step instead of
  11.1 s on Qwen3-8B.
- **Fixes for verl, SGLang and PEFT integration problems**, such as hangs, memory leaks and wrong
  log-probs on hybrid models. Each has an [off switch and an explanation](docs/patches.md).

## Requirements

| To do this | You need |
|---|---|
| Prepare data, validate configs, run the tests | Python 3.10 to 3.12 |
| Train | Linux, Docker with the NVIDIA Container Toolkit, an NVIDIA GPU with bf16 support (tested on 8x H100 80 GB) |

## Quick start

**1. Install and check the example without a GPU**

```bash
git clone https://github.com/psidharth567/grpo-library && cd grpo-library
pip install -e .
grpo-lib train --config examples/quickstart/config.yaml --dry-run
```

**2. Build the image on a GPU machine and train**

```bash
scripts/build.sh
scripts/run.sh examples/quickstart/config.yaml
```

This trains Qwen3-8B on 200 arithmetic questions for 20 steps. Metrics go to
`outputs/quickstart/metrics.jsonl`, and a standard PEFT adapter is saved in
`outputs/quickstart/global_step_20/actor/lora_adapter/`.

**On a single GPU** with 80 GB, use the smaller version of the same example:

```bash
GPUS=0 scripts/run.sh examples/quickstart/config-1gpu.yaml
```

For your own configs, set `distributed.n_gpus_per_node: 1` and `rollout.tensor_parallel_size: 1`. The
engine and the trainer each hold a copy of the model, so 80 GB is realistic for models up to about 8B.

**On a consumer GPU**, start with the 0.6B version, `examples/quickstart/config-small.yaml`. GeForce cards
need driver 570 or newer.

## Use your own task

**Data** is a `.jsonl` file:

```json
{"prompt": "What is 12 * 7?", "answer": "84"}
{"prompt": [{"role": "user", "content": "Name a prime above 10."}], "answer": "11", "level": "easy"}
```

`prompt` can be a string or a list of chat messages. Extra fields such as `level` are passed to the
reward in `extra_info`. The last 5% of rows (at most 256) become the validation set unless you set
`data.val_path`.

**Reward** is a function in a Python file:

```python
def compute_score(solution_str, ground_truth, extra_info=None):
    return float(ground_truth in solution_str)
```

Name the first argument `transcript` to receive the whole conversation as a list of messages.

**Config** needs little more than the two paths:

```yaml
version: 1
run_name: my-task
model: {name: qwen3-8b}
data: {path: data/train.jsonl, train_batch_size: 32, max_response_length: 1024}
reward: {path: rewards/my_reward.py}
rollout: {n: 8, tensor_parallel_size: 4, gpu_memory_utilization: 0.35}
actor: {ppo_mini_batch_size: 32, enable_gradient_checkpointing: true}
training: {output_dir: outputs/my-task, max_steps: 200}
```

All fields are in [docs/configuration.md](docs/configuration.md). Unknown fields are errors, so a typo
can't silently do nothing.

<details>
<summary>The same from Python, inside the training image</summary>

```python
import grpo_library.api as grpo


def reward(transcript, ground_truth, extra_info=None):
    return float(ground_truth in transcript[-1]["content"])


grpo.train(
    reward,
    model="qwen3-8b",
    max_steps=200,
    extra_config={"data": {"path": "data/train.jsonl"}},
)
```

</details>

## Models

| Family | Registry keys | Trained in testing |
|---|---|---|
| Qwen3 | `qwen3-0.6b`, `qwen3-1.7b`, `qwen3-4b`, `qwen3-8b`, `qwen3-14b`, `qwen3-32b` | 8B |
| Llama 3 | `llama-3.2-1b-instruct`, `llama-3.2-3b-instruct`, `llama-3.1-8b-instruct` | |
| Qwen3.5 and 3.8 | `qwen3.5-9b`, `qwen3.5-35b-a3b` (MoE), `qwen3.8-27b` | 35B-A3B, 27B |
| Gemma 4 | `gemma4-26b-a4b-it` (MoE), `gemma4-31b-it` | 26B-A4B |
| OLMo 3 | `olmo3-32b-think-dpo` | |
| DeepSeek-R1-Distill | `deepseek-r1-distill-llama-8b` | |

The larger models have a short smoke-test config in [`configs/examples/`](configs/examples). Llama models are
gated: accept the license on Hugging Face and set `HF_TOKEN`.

## How it works

```mermaid
flowchart LR
    C[Config, data, reward] --> L[grpo-lib<br/>validates, builds verl options]
    L --> R[SGLang rollouts<br/>base + adapter]
    R --> W[Reward]
    W --> T[FSDP trainer]
    T -->|adapter only| R
```

verl does the training. This library adds a validated config, data and reward handling, and patches
for the trainer, rollout and sync paths.

## Good to know

- **A run that finishes at once may have trained nothing.** If `output_dir` holds a checkpoint that already
  reached `max_steps`, the run resumes from it, does zero steps and exits normally. Use a new directory.
- **Reward is flat or odd?** Set `GRPO_ROLLOUT_LOG_PROBS=1` for one step. It shows whether the trainer and the
  engine agree on the model, which the reward curve can't tell you. See
  [checking a run](docs/patches.md#checking-a-run).
- **Out of memory depends on where it happens.** In the actor update, lower
  `actor.ppo_max_token_len_per_gpu` (8192 or less for Gemma 4, because of its large vocabulary). During weight
  sync, lower `rollout.gpu_memory_utilization`.
- **On a shared GPU, set `GRPO_SGLANG_MEMORY_SAVER=0`.** The engine normally frees its cache during the update,
  and another process can take that memory before the engine gets it back.
- **`actor/entropy` is NaN by default.** The pass that computes it is skipped to save time. Set
  `GRPO_SKIP_OLD_LOGPROB=0` to log it.

## Documentation

- [Configuration](docs/configuration.md): every field, and the runtime switches
- [Patches](docs/patches.md): what is changed in verl and SGLang, and why
- [Performance](docs/performance.md): step times and memory on 8x H100
- [Multi-node](docs/multi-node.md)

## Related

[finetune-library](https://github.com/psidharth567/finetune-library) (CPT, SFT, DPO) and
[inference-library](https://github.com/psidharth567/inference-library) (serving, batch generation).

## License

[Apache-2.0](LICENSE). `patches/` modifies verl and `docker/*.patch` modifies SGLang (both
Apache-2.0). The built-in math reward is adapted from EleutherAI's LM Evaluation Harness.
