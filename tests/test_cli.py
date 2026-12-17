"""CLI smoke tests for gridgrpo entrypoints."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from gridgrpo._compat import resolve_model_dtype_kwarg
from gridgrpo.evaluate import parse_args as parse_eval_args
from gridgrpo.sudoku_generator import board_key
from gridgrpo.sudoku_generator import main as generate_main
from gridgrpo.train import build_grpo_config_kwargs, load_or_generate_datasets
from gridgrpo.train import parse_args as parse_train_args


def test_generate_cli_writes_leakage_free_files(tmp_path: Path) -> None:
    generate_main(
        [
            "--train-size",
            "10",
            "--val-size",
            "5",
            "--min-masked",
            "4",
            "--max-masked",
            "6",
            "--seed",
            "123",
            "--output-dir",
            str(tmp_path),
        ]
    )

    train_path = tmp_path / "sudoku_train.json"
    val_path = tmp_path / "sudoku_val.json"
    assert train_path.exists()
    assert val_path.exists()

    train_data = json.loads(train_path.read_text(encoding="utf-8"))
    val_data = json.loads(val_path.read_text(encoding="utf-8"))
    assert len(train_data) == 10
    assert len(val_data) == 5
    train_keys = {board_key(item["puzzle"]) for item in train_data}
    val_keys = {board_key(item["puzzle"]) for item in val_data}
    assert train_keys.isdisjoint(val_keys)


def test_train_and_eval_arg_parsers_support_both_flag_styles() -> None:
    train_args = parse_train_args(["--model_name", "my/model", "--dry_run", "--seed", "7"])
    assert train_args.model_name == "my/model"
    assert train_args.dry_run is True
    assert train_args.seed == 7

    eval_args = parse_eval_args(
        ["--model-name", "my/model", "--num-samples", "12", "--output-json", "out.json"]
    )
    assert eval_args.model_name == "my/model"
    assert eval_args.num_samples == 12
    assert eval_args.output_json == Path("out.json")


def test_load_or_generate_datasets_reuses_existing_files(tmp_path: Path) -> None:
    train_path = tmp_path / "train.json"
    val_path = tmp_path / "val.json"
    train_path.write_text(json.dumps([{"prompt": "p1"}]), encoding="utf-8")
    val_path.write_text(json.dumps([{"prompt": "p2"}]), encoding="utf-8")

    train_data, val_data = load_or_generate_datasets(train_path, val_path, seed=1)
    assert train_data == [{"prompt": "p1"}]
    assert val_data == [{"prompt": "p2"}]


def test_load_or_generate_datasets_errors_when_only_one_file_exists(tmp_path: Path) -> None:
    train_path = tmp_path / "train.json"
    val_path = tmp_path / "val.json"
    sentinel = [{"prompt": "keep-me"}]
    train_path.write_text(json.dumps(sentinel), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="Missing dataset"):
        load_or_generate_datasets(train_path, val_path, seed=1)

    assert json.loads(train_path.read_text(encoding="utf-8")) == sentinel


def test_train_arg_validation_and_version_compat_helpers() -> None:
    with pytest.raises(SystemExit):
        parse_train_args(["--group-size", "1"])

    assert resolve_model_dtype_kwarg("4.46.0") == "torch_dtype"
    assert resolve_model_dtype_kwarg("4.56.0") == "dtype"
    assert resolve_model_dtype_kwarg("5.20.0") == "dtype"

    @dataclasses.dataclass
    class _V4Config:
        warmup_ratio: float = 0.0

    @dataclasses.dataclass
    class _V5Config:
        warmup_steps: float = 0.0

    v4_kwargs = build_grpo_config_kwargs(
        output_dir=Path("out"),
        learning_rate=5e-6,
        epochs=2,
        batch_size=1,
        accumulation_steps=6,
        group_size=6,
        max_completion_length=256,
        use_cuda=True,
        use_bf16=True,
        seed=42,
        dry_run=False,
        grpo_config_cls=_V4Config,
        transformers_version="4.50.0",
    )
    assert v4_kwargs["warmup_ratio"] == 0.1
    assert "warmup_steps" not in v4_kwargs
    assert v4_kwargs["per_device_eval_batch_size"] == 6
    assert v4_kwargs["temperature"] == 0.9
    assert v4_kwargs["top_p"] == 0.95
    assert "generation_kwargs" not in v4_kwargs

    v5_kwargs = build_grpo_config_kwargs(
        output_dir=Path("out"),
        learning_rate=5e-6,
        epochs=1,
        batch_size=1,
        accumulation_steps=8,
        group_size=8,
        max_completion_length=256,
        use_cuda=False,
        use_bf16=False,
        seed=42,
        dry_run=True,
        grpo_config_cls=_V5Config,
        transformers_version="5.20.0",
    )
    assert v5_kwargs["warmup_steps"] == 0.1
    assert "warmup_ratio" not in v5_kwargs
