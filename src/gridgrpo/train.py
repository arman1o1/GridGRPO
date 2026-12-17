"""GRPO fine-tuning CLI for 4x4 Sudoku logic puzzles."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from gridgrpo._compat import (
    configure_utf8_stdio,
    parse_major_minor,
    resolve_compute_dtype,
    resolve_model_dtype_kwarg,
)
from gridgrpo.reward_functions import (
    clue_reward,
    correctness_reward,
    format_reward,
    sudoku_rules_reward,
    think_length_reward,
)
from gridgrpo.sudoku_generator import generate_train_val_splits


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for GRPO training."""
    parser = argparse.ArgumentParser(description="GRPO fine-tuning for 4x4 Sudoku logic puzzles.")
    parser.add_argument(
        "--model-name",
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Base model to fine-tune from Hugging Face Hub.",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        type=Path,
        default=Path("./results/sudoku_grpo"),
        help="Directory to save the fine-tuned adapter and checkpoints.",
    )
    parser.add_argument(
        "--train-data",
        "--train_data",
        type=Path,
        default=Path("data/sudoku_train.json"),
        help="Path to the JSON training dataset (auto-generated if missing).",
    )
    parser.add_argument(
        "--val-data",
        "--val_data",
        type=Path,
        default=Path("data/sudoku_val.json"),
        help="Path to the JSON validation dataset (auto-generated if missing).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-6,
        help="Learning rate.",
    )
    parser.add_argument(
        "--group-size",
        "--group_size",
        type=int,
        default=8,
        help="Number of generations per prompt in GRPO.",
    )
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        type=int,
        default=1,
        help="Per-device train batch size.",
    )
    parser.add_argument(
        "--accumulation-steps",
        "--accumulation_steps",
        type=int,
        default=8,
        help="Gradient accumulation steps.",
    )
    parser.add_argument(
        "--max-completion-length",
        "--max_completion_length",
        type=int,
        default=384,
        help="Maximum generated completion length in tokens.",
    )
    parser.add_argument(
        "--lora-r",
        "--lora_r",
        type=int,
        default=16,
        help="LoRA rank.",
    )
    parser.add_argument(
        "--lora-alpha",
        "--lora_alpha",
        type=int,
        default=32,
        help="LoRA scaling factor alpha.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for dataset generation and training.",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Load the base model in 4-bit precision using bitsandbytes.",
    )
    parser.add_argument(
        "--dry-run",
        "--dry_run",
        action="store_true",
        help="Run on a tiny 2-sample subset for 1 epoch to verify paths and setup.",
    )
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be >= 1.")
    if args.group_size < 2:
        parser.error("--group-size must be >= 2.")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1.")
    if args.accumulation_steps < 1:
        parser.error("--accumulation-steps must be >= 1.")
    if args.max_completion_length < 1:
        parser.error("--max-completion-length must be >= 1.")
    if args.lora_r < 1:
        parser.error("--lora-r must be >= 1.")
    if args.lora_alpha < 1:
        parser.error("--lora-alpha must be >= 1.")
    return args


def load_or_generate_datasets(
    train_path: Path,
    val_path: Path,
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load train/val JSON datasets from disk, or generate leakage-free splits if both are missing."""
    train_exists = train_path.exists()
    val_exists = val_path.exists()
    if not train_exists and not val_exists:
        print("Data files not found. Auto-generating leakage-free train/val datasets...")
        train_path.parent.mkdir(parents=True, exist_ok=True)
        val_path.parent.mkdir(parents=True, exist_ok=True)
        train_data, val_data = generate_train_val_splits(
            train_size=1000,
            val_size=200,
            min_masked=4,
            max_masked=7,
            seed=seed,
        )
        train_path.write_text(
            json.dumps(train_data, indent=2, allow_nan=False), encoding="utf-8", newline="\n"
        )
        val_path.write_text(
            json.dumps(val_data, indent=2, allow_nan=False), encoding="utf-8", newline="\n"
        )
        print(f"Generated datasets: {len(train_data)} train samples, {len(val_data)} val samples.")
        return train_data, val_data

    if train_exists != val_exists:
        missing = val_path if train_exists else train_path
        existing = train_path if train_exists else val_path
        raise FileNotFoundError(
            f"Missing dataset '{missing}' while '{existing}' already exists. "
            "Provide both files or delete the existing file to auto-generate matching splits."
        )

    train_data = json.loads(train_path.read_text(encoding="utf-8"))
    val_data = json.loads(val_path.read_text(encoding="utf-8"))
    print(f"Loaded datasets: {len(train_data)} train samples, {len(val_data)} val samples.")
    return train_data, val_data


def build_grpo_config_kwargs(
    *,
    output_dir: Path,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    accumulation_steps: int,
    group_size: int,
    max_completion_length: int,
    use_cuda: bool,
    use_bf16: bool,
    seed: int,
    dry_run: bool,
    grpo_config_cls: type[Any],
    transformers_version: str,
) -> dict[str, Any]:
    """Build ``GRPOConfig`` keyword arguments compatible with Transformers v4 and v5."""
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.1,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": group_size,
        "gradient_accumulation_steps": accumulation_steps,
        "num_generations": group_size,
        "max_completion_length": max_completion_length,
        "temperature": 0.9,
        "top_p": 0.95,
        "logging_steps": 1 if dry_run else 10,
        "eval_strategy": "steps",
        "eval_steps": 1 if dry_run else 50,
        "save_steps": 1 if dry_run else 50,
        "save_total_limit": 2,
        "bf16": use_bf16,
        "fp16": use_cuda and not use_bf16,
        "seed": seed,
        "remove_unused_columns": False,
        "report_to": [],
    }
    config_fields = (
        {f.name for f in dataclasses.fields(grpo_config_cls)}
        if dataclasses.is_dataclass(grpo_config_cls)
        else set()
    )
    if "warmup_ratio" in config_fields and parse_major_minor(transformers_version) < (5, 0):
        kwargs["warmup_ratio"] = 0.1
    else:
        kwargs["warmup_steps"] = 0.1
    return kwargs


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for GRPO fine-tuning."""
    configure_utf8_stdio()
    args = parse_args(argv)

    try:
        import torch
        import transformers
        from datasets import Dataset
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are missing. Install them with: pip install -e '.[train]'"
        ) from exc

    train_data, val_data = load_or_generate_datasets(args.train_data, args.val_data, seed=args.seed)

    train_dataset = Dataset.from_list([{"prompt": x["prompt"]} for x in train_data])
    val_dataset = Dataset.from_list([{"prompt": x["prompt"]} for x in val_data])

    output_dir = args.output_dir
    epochs = args.epochs
    if args.dry_run:
        train_dataset = train_dataset.select(range(min(2, len(train_dataset))))
        val_dataset = val_dataset.select(range(min(1, len(val_dataset))))
        epochs = 1
        if output_dir == Path("./results/sudoku_grpo"):
            output_dir = Path("./results/sudoku_grpo_dry_run")
        print("Dry run mode: dataset reduced to 2 train samples, 1 val sample, 1 epoch.")

    use_cuda, use_bf16, compute_dtype = resolve_compute_dtype(torch)
    if args.quantize and not use_cuda:
        raise RuntimeError("--quantize requires a CUDA-capable GPU.")

    bnb_config = None
    if args.quantize:
        print("Enabling 4-bit NF4 quantization...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    print(f"Loading tokenizer for model: {args.model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print(f"Loading model: {args.model_name}...")
    transformers_version = getattr(transformers, "__version__", "4.46.0")
    dtype_kwarg = resolve_model_dtype_kwarg(transformers_version)
    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": (
            {"": int(os.environ.get("LOCAL_RANK", "0"))} if use_cuda and args.quantize else None
        ),
        dtype_kwarg: compute_dtype,
    }
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config

    model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    if args.quantize:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        if hasattr(model, "config"):
            model.config.use_cache = False
        print("Prepared 4-bit model with gradient checkpointing (use_cache=False).")
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "config"):
            model.config.use_cache = False
        print("Gradient checkpointing enabled (use_cache=False).")

    training_args = GRPOConfig(
        **build_grpo_config_kwargs(
            output_dir=output_dir,
            learning_rate=args.lr,
            epochs=epochs,
            batch_size=args.batch_size,
            accumulation_steps=args.accumulation_steps,
            group_size=args.group_size,
            max_completion_length=args.max_completion_length,
            use_cuda=use_cuda,
            use_bf16=use_bf16,
            seed=args.seed,
            dry_run=args.dry_run,
            grpo_config_cls=GRPOConfig,
            transformers_version=transformers_version,
        )
    )

    print("Initializing GRPOTrainer...")
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[
            format_reward,
            clue_reward,
            sudoku_rules_reward,
            correctness_reward,
            think_length_reward,
        ],
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    print("Starting training...")
    trainer.train()

    print(f"Saving fine-tuned adapter to {output_dir}...")
    trainer.save_model(str(output_dir))
    print("Training completed successfully!")


if __name__ == "__main__":
    main()
