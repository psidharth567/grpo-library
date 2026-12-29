"""Dataset preparation (CPU only)."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("pyarrow")

import pandas as pd

from grpo_library.data import prepare_from_config, prepare_smoke_dataset, read_jsonl


def _config(tmp_path, **data):
    fields = dict(
        val_path=None,
        path=None,
        prepared_dir=None,
        cache_dir=str(tmp_path / "cache"),
        system_prompt=None,
        system_prompt_file=None,
    )
    return SimpleNamespace(run_name="run", data=SimpleNamespace(**{**fields, **data}))


def test_smoke_rows_carry_the_prompt_for_transcript_rewards(tmp_path):
    train, val = prepare_smoke_dataset(tmp_path, system_prompt="sys")
    df = pd.read_parquet(train)
    assert len(df) == 8 and val.exists()
    row = df.iloc[0]
    assert [m["role"] for m in row["prompt"]] == ["system", "user"]
    assert [dict(m) for m in row["extra_info"]["prompt"]] == [dict(m) for m in row["prompt"]]


@pytest.mark.parametrize("field", ["path", "prepared_dir"])
def test_missing_dataset_is_an_error_not_a_smoke_run(tmp_path, field):
    with pytest.raises(FileNotFoundError, match=f"data.{field}"):
        prepare_from_config(_config(tmp_path, **{field: str(tmp_path / "typo")}))


def test_named_dataset_is_used(tmp_path):
    train, val = prepare_smoke_dataset(tmp_path / "real")
    assert prepare_from_config(_config(tmp_path, path=str(tmp_path / "real"))) == (train, val)


def test_missing_system_prompt_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="system_prompt_file"):
        prepare_from_config(_config(tmp_path, system_prompt_file="/nope.txt"))


def _write(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def test_jsonl_becomes_verl_rows(tmp_path):
    path = _write(
        tmp_path / "math.jsonl",
        {"question": "2+2?", "answer": 4, "level": "easy"},
        {
            "prompt": [{"role": "system", "content": "own"}, {"role": "user", "content": "x"}],
            "solution": "y",
        },
    )
    first, second = read_jsonl(path, system_prompt="shared")
    assert first["prompt"] == [
        {"role": "system", "content": "shared"},
        {"role": "user", "content": "2+2?"},
    ]
    assert first["reward_model"]["ground_truth"] == "4"
    assert first["data_source"] == "math"
    assert first["extra_info"]["level"] == "easy"  # other fields reach the reward
    assert first["extra_info"]["prompt"] == first["prompt"]
    assert second["prompt"][0]["content"] == "own"  # a row's own system prompt wins


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("{oops", "invalid JSON"),
        ("[]", "expected a JSON object"),
        ('{"prompt": "x"}', "needs one of answer"),
        ('{"answer": "x"}', "needs one of prompt"),
    ],
)
def test_jsonl_errors_name_the_line(tmp_path, line, message):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"prompt": "a", "answer": "b"}\n' + line + "\n")
    with pytest.raises(ValueError, match=f"bad.jsonl:2: {message}"):
        read_jsonl(path)


def test_jsonl_split_and_val_path(tmp_path):
    rows = [{"prompt": f"q{i}", "answer": str(i)} for i in range(40)]
    path = _write(tmp_path / "t.jsonl", *rows)
    train, val = prepare_from_config(_config(tmp_path, path=path))
    assert (len(pd.read_parquet(train)), len(pd.read_parquet(val))) == (38, 2)
    val_path = _write(tmp_path / "v.jsonl", *rows[:5])
    train, val = prepare_from_config(_config(tmp_path, path=path, val_path=val_path))
    assert (len(pd.read_parquet(train)), len(pd.read_parquet(val))) == (40, 5)
