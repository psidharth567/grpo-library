"""Dataset preparation for verl GRPO training."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import pandas as pd

from grpo_library.config import ExperimentConfig


def _resolve_system_prompt(config: ExperimentConfig) -> str | None:
    if config.data.system_prompt_file:
        p = Path(config.data.system_prompt_file)
        if not p.is_file():
            raise FileNotFoundError(f"data.system_prompt_file does not exist: {p}")
        return p.read_text().strip()
    return config.data.system_prompt


def _row(
    question: str, answer: str, source: str = "smoke_math", system_prompt: str | None = None
) -> dict:
    if system_prompt:
        prompt = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
    else:
        prompt = [{"role": "user", "content": question}]
    return {
        "data_source": source,
        "prompt": prompt,
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": answer},
        # Transcript rewards rebuild the conversation from extra_info["prompt"].
        "extra_info": {"split": "smoke", "prompt": prompt},
    }


def build_smoke_rows(system_prompt: str | None = None) -> list[dict]:
    pairs = [
        ("What is 17 + 25? Output the final answer within \\boxed{}.", "42"),
        ("What is 9 * 7? Output the final answer within \\boxed{}.", "63"),
        ("What is 144 / 12? Output the final answer within \\boxed{}.", "12"),
        ("What is 2^10? Output the final answer within \\boxed{}.", "1024"),
        ("What is 15 - 8? Output the final answer within \\boxed{}.", "7"),
        ("What is 11 + 14? Output the final answer within \\boxed{}.", "25"),
        ("What is 6 * 8? Output the final answer within \\boxed{}.", "48"),
        ("What is 81 / 9? Output the final answer within \\boxed{}.", "9"),
        ("What is 3^4? Output the final answer within \\boxed{}.", "81"),
        ("What is 100 - 37? Output the final answer within \\boxed{}.", "63"),
    ]
    return [_row(q, a, system_prompt=system_prompt) for q, a in pairs]


def prepare_smoke_dataset(
    output_dir: str | Path, system_prompt: str | None = None
) -> tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = build_smoke_rows(system_prompt=system_prompt)
    train_path = out / "train.parquet"
    val_path = out / "val_smoke.parquet"
    pd.DataFrame(rows[:8]).to_parquet(train_path, index=False)
    pd.DataFrame(rows[8:]).to_parquet(val_path, index=False)
    meta = {"train_rows": 8, "val_rows": 2, "kind": "smoke"}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    return train_path, val_path


def _find_split_files(root: Path, field: str) -> tuple[Path, Path]:
    train = root / "train.parquet"
    val = next(iter(sorted(root.glob("val*.parquet"))), None)
    if not train.is_file() or val is None:
        raise FileNotFoundError(
            f"{field}={root} must be a directory with train.parquet and val*.parquet"
        )
    return train, val


PROMPT_FIELDS = ("prompt", "question", "problem", "messages")
ANSWER_FIELDS = ("answer", "ground_truth", "solution")


def _first(row: dict, fields: tuple[str, ...], where: str):
    for field in fields:
        if row.get(field) not in (None, ""):
            return row[field]
    raise ValueError(
        f"{where}: needs one of {', '.join(fields)}; found {', '.join(row) or 'nothing'}"
    )


def read_jsonl(path: str | Path, system_prompt: str | None = None) -> list[dict]:
    """Convert ``{"prompt": ..., "answer": ...}`` lines to verl rows.

    ``prompt`` is a string or a list of ``{"role", "content"}`` messages. Every other field is
    kept in ``extra_info``, where the reward function can read it.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"dataset not found: {path}")
    rows = []
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            where = f"{path}:{number}"
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{where}: invalid JSON ({error.msg})") from None
            if not isinstance(raw, dict):
                raise ValueError(f"{where}: expected a JSON object")
            prompt = _first(raw, PROMPT_FIELDS, where)
            answer = _first(raw, ANSWER_FIELDS, where)
            if isinstance(prompt, str):
                prompt = [{"role": "user", "content": prompt}]
            if system_prompt and prompt[0].get("role") != "system":
                prompt = [{"role": "system", "content": system_prompt}, *prompt]
            extra = {k: v for k, v in raw.items() if k not in PROMPT_FIELDS + ANSWER_FIELDS}
            rows.append(
                {
                    "data_source": str(raw.get("data_source", path.stem)),
                    "prompt": prompt,
                    "ability": str(raw.get("ability", "general")),
                    "reward_model": {"style": "rule", "ground_truth": str(answer)},
                    "extra_info": {**extra, "index": len(rows), "prompt": prompt},
                }
            )
    if not rows:
        raise ValueError(f"dataset is empty: {path}")
    return rows


def _prepare_jsonl(config: ExperimentConfig) -> tuple[Path, Path]:
    system_prompt = _resolve_system_prompt(config)
    train = read_jsonl(config.data.path, system_prompt)
    if config.data.val_path:
        val = read_jsonl(config.data.val_path, system_prompt)
    else:
        if len(train) < 2:
            raise ValueError(f"{config.data.path}: needs at least 2 rows, or set data.val_path")
        held_out = max(1, min(256, len(train) // 20))
        train, val = train[:-held_out], train[-held_out:]
    out = Path(config.data.cache_dir) / config.run_name
    out.mkdir(parents=True, exist_ok=True)
    paths = out / "train.parquet", out / "val.parquet"
    for rows, path in zip((train, val), paths, strict=True):
        pd.DataFrame(rows).to_parquet(path, index=False)
    (out / "metadata.json").write_text(
        json.dumps({"train_rows": len(train), "val_rows": len(val), "source": config.data.path})
    )
    return paths


def prepare_from_config(config: ExperimentConfig) -> tuple[Path, Path]:
    """Return (train, val) parquet paths for a config.

    ``data.path`` is a ``.jsonl`` file or a directory in verl's parquet format. The built-in
    arithmetic smoke set is used only when the config names no dataset. A dataset that is named
    but missing is an error: falling back would train on the smoke set unnoticed.
    """
    if config.data.path and config.data.path.endswith((".jsonl", ".json")):
        return _prepare_jsonl(config)
    if (config.data.prepared_dir or config.data.path) and _resolve_system_prompt(config):
        warnings.warn(
            "data.system_prompt is ignored for parquet datasets; add it to the prompt column",
            stacklevel=2,
        )
    if config.data.prepared_dir:
        return _find_split_files(Path(config.data.prepared_dir), "data.prepared_dir")
    if config.data.path:
        return _find_split_files(Path(config.data.path), "data.path")
    out = Path(config.data.cache_dir) / config.run_name
    return prepare_smoke_dataset(out, system_prompt=_resolve_system_prompt(config))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare GRPO parquet datasets")
    parser.add_argument("--config", help="Experiment YAML config")
    parser.add_argument("--output-dir", help="Output directory for smoke data")
    parser.add_argument("--system-prompt", help="System prompt string")
    parser.add_argument("--system-prompt-file", help="Path to system prompt file")
    args = parser.parse_args()

    if args.config:
        from grpo_library.config import load_config

        config = load_config(args.config)
        train, val = prepare_from_config(config)
    elif args.output_dir:
        sp = None
        if args.system_prompt_file and Path(args.system_prompt_file).is_file():
            sp = Path(args.system_prompt_file).read_text().strip()
        elif args.system_prompt:
            sp = args.system_prompt
        train, val = prepare_smoke_dataset(args.output_dir, system_prompt=sp)
    else:
        parser.error("Provide --config or --output-dir")

    print(f"train: {train}")
    print(f"val: {val}")


if __name__ == "__main__":
    main()
