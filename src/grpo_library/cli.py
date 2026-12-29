"""CLI entry point."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

from grpo_library.config import load_config
from grpo_library.data import prepare_from_config, prepare_smoke_dataset
from grpo_library.init_project import init_project
from grpo_library.launcher import build_verl_overrides, run_training


def _cmd_init(args: argparse.Namespace) -> int:
    path = init_project(
        project_root=args.project_root,
        run_name=args.run_name,
        model=args.model,
        reward_path=args.reward,
        reward_name=args.reward_name,
        output_subdir=args.output_subdir,
        system_prompt=args.system_prompt,
        system_prompt_file=args.system_prompt_file,
    )
    print(path)
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    if args.config:
        train, val = prepare_from_config(load_config(args.config))
    elif args.output_dir:
        system_prompt = args.system_prompt
        if args.system_prompt_file:
            system_prompt = Path(args.system_prompt_file).read_text().strip()
        train, val = prepare_smoke_dataset(args.output_dir, system_prompt=system_prompt)
    else:
        raise ValueError("prepare-data needs --config or --output-dir")
    print(f"train={train}\nval={val}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.dry_run:
        train, val = prepare_from_config(config)
        print(
            f"config OK: {config.run_name}\nmodel: {config.model.name}\ntrain: {train}\nval: {val}"
        )
        print("verl overrides:")
        for override in build_verl_overrides(config):
            print(f"  {override}")
        return 0
    return run_training(config)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="grpo-lib", description="GRPO + LoRA training toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Scaffold a project GRPO config")
    p_init.add_argument("--project-root", required=True)
    p_init.add_argument("--run-name", required=True)
    p_init.add_argument("--model", required=True)
    p_init.add_argument("--reward", required=True, help="Path to reward .py file")
    p_init.add_argument("--reward-name", default="compute_score")
    p_init.add_argument("--output-subdir", default="grpo")
    p_init.add_argument("--system-prompt", default=None, help="System prompt string")
    p_init.add_argument("--system-prompt-file", default=None, help="File containing system prompt")
    p_init.set_defaults(func=_cmd_init)

    p_prep = sub.add_parser("prepare-data", help="Prepare parquet training data")
    p_prep.add_argument("--config")
    p_prep.add_argument("--output-dir")
    p_prep.add_argument("--system-prompt", default=None)
    p_prep.add_argument("--system-prompt-file", default=None)
    p_prep.set_defaults(func=_cmd_prepare)

    p_train = sub.add_parser("train", help="Run GRPO training via verl")
    p_train.add_argument("--config", required=True)
    p_train.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the config and data, print the verl overrides",
    )
    p_train.set_defaults(func=_cmd_train)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, KeyError, ValueError, yaml.YAMLError) as error:
        # Mostly user errors (missing file, bad field; pydantic errors are ValueErrors), where the
        # message is enough. GRPO_DEBUG=1 shows the traceback.
        if os.environ.get("GRPO_DEBUG") == "1":
            raise
        message = error.args[0] if isinstance(error, KeyError) and error.args else error
        print(f"error: {message}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
