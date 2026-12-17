"""Evaluation utilities and CLI for the 4x4 Sudoku GRPO reasoner."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from gridgrpo._compat import (
    configure_utf8_stdio,
    resolve_compute_dtype,
    resolve_model_dtype_kwarg,
)
from gridgrpo.reward_functions import parse_grid
from gridgrpo.sudoku_generator import Board, Sudoku4x4

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_BACKTRACKING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(wait|no|instead|error|mistake|incorrect)\b"),
    re.compile(r"\b(backtrack|re-evaluate|re-examine|let's retry|correction)\b"),
    re.compile(r"let's check"),
    re.compile(r"doesn't work"),
)


def check_sudoku_rules(grid: Board) -> bool:
    """Verify that all rows, columns, and 2x2 boxes contain unique digits 1-4."""
    return Sudoku4x4.is_valid_grid(grid)


def check_clues_match(grid: Board, puzzle: Board) -> bool:
    """Verify that all non-zero clues from ``puzzle`` match ``grid``."""
    if not Sudoku4x4.has_valid_shape(grid, allow_zero=True) or not Sudoku4x4.has_valid_shape(
        puzzle, allow_zero=True
    ):
        return False
    return Sudoku4x4.clues_match(grid, puzzle)


def extract_think_block(completion: str) -> str:
    """Extract stripped reasoning text inside ``<think>...</think>``, or empty string."""
    match = _THINK_BLOCK_RE.search(completion)
    return match.group(1).strip() if match else ""


def detect_backtracking(think_block: str) -> bool:
    """Detect verbal self-correction or backtracking cues inside a thinking trace."""
    lowered = think_block.lower()
    return any(pattern.search(lowered) for pattern in _BACKTRACKING_PATTERNS)


def evaluate_completion(puzzle: Board, completion: str) -> dict[str, Any]:
    """Evaluate a single model completion against a 4x4 Sudoku puzzle."""
    think_content = extract_think_block(completion)
    parsed = parse_grid(completion)

    is_format_ok = parsed is not None
    is_clues_ok = parsed is not None and check_clues_match(parsed, puzzle)
    is_rules_ok = parsed is not None and check_sudoku_rules(parsed)
    is_correct = is_clues_ok and is_rules_ok

    return {
        "format_valid": is_format_ok,
        "clues_match": is_clues_ok,
        "rules_met": is_rules_ok,
        "correct": is_correct,
        "has_think_block": bool(think_content),
        "think_length": len(think_content),
        "backtracking_detected": detect_backtracking(think_content) if think_content else False,
        "parsed_grid": parsed,
    }


def summarize_results(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-sample evaluation dictionaries into summary counts and rates."""
    total = len(results)
    if total == 0:
        return {
            "total_samples": 0,
            "format_successes": 0,
            "format_success_rate": 0.0,
            "clues_matched": 0,
            "clues_match_rate": 0.0,
            "rules_satisfied": 0,
            "rules_satisfaction_rate": 0.0,
            "fully_correct": 0,
            "accuracy": 0.0,
            "think_blocks_found": 0,
            "avg_think_length": 0.0,
            "backtracking_count": 0,
            "backtracking_rate": 0.0,
        }

    format_successes = sum(1 for r in results if r["format_valid"])
    clues_matched = sum(1 for r in results if r["clues_match"])
    rules_satisfied = sum(1 for r in results if r["rules_met"])
    fully_correct = sum(1 for r in results if r["correct"])

    think_results = [r for r in results if r["has_think_block"]]
    think_blocks_found = len(think_results)
    avg_think_length = (
        sum(r["think_length"] for r in think_results) / think_blocks_found
        if think_blocks_found > 0
        else 0.0
    )
    backtracking_count = sum(1 for r in think_results if r["backtracking_detected"])
    backtracking_rate = backtracking_count / think_blocks_found if think_blocks_found > 0 else 0.0

    return {
        "total_samples": total,
        "format_successes": format_successes,
        "format_success_rate": format_successes / total,
        "clues_matched": clues_matched,
        "clues_match_rate": clues_matched / total,
        "rules_satisfied": rules_satisfied,
        "rules_satisfaction_rate": rules_satisfied / total,
        "fully_correct": fully_correct,
        "accuracy": fully_correct / total,
        "think_blocks_found": think_blocks_found,
        "avg_think_length": avg_think_length,
        "backtracking_count": backtracking_count,
        "backtracking_rate": backtracking_rate,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate Sudoku GRPO reasoner model.")
    parser.add_argument(
        "--model-name",
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Base model name or local path on Hugging Face.",
    )
    parser.add_argument(
        "--adapter-path",
        "--adapter_path",
        type=str,
        default=None,
        help="Path to a fine-tuned LoRA adapter (optional).",
    )
    parser.add_argument(
        "--test-data",
        "--test_data",
        type=Path,
        default=Path("data/sudoku_val.json"),
        help="Path to the Sudoku JSON evaluation dataset.",
    )
    parser.add_argument(
        "--num-samples",
        "--num_samples",
        type=int,
        default=50,
        help="Maximum number of samples to evaluate.",
    )
    parser.add_argument(
        "--max-new-tokens",
        "--max_new_tokens",
        type=int,
        default=384,
        help="Maximum tokens to generate per puzzle.",
    )
    parser.add_argument(
        "--output-json",
        "--output_json",
        type=Path,
        default=None,
        help="Optional path to save structured evaluation metrics as JSON.",
    )
    args = parser.parse_args(argv)
    if args.num_samples < 0:
        parser.error("--num-samples must be >= 0.")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be >= 1.")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for evaluating a base or LoRA-tuned model on 4x4 Sudoku."""
    configure_utf8_stdio()
    args = parse_args(argv)

    if not args.test_data.exists():
        raise FileNotFoundError(
            f"Test data file '{args.test_data}' not found. Run `gridgrpo-generate` first."
        )

    test_data = json.loads(args.test_data.read_text(encoding="utf-8"))
    samples = test_data[: args.num_samples]
    if not samples:
        print("No samples to evaluate (dataset empty or --num-samples == 0).")
        return

    try:
        import torch
        import transformers
        from peft import PeftModel
        from tqdm import tqdm
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Evaluation dependencies are missing. Install them with: pip install -e '.[train]'"
        ) from exc

    print(f"Loaded {len(samples)} test cases from {args.test_data}.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    use_cuda, _use_bf16, torch_dtype = resolve_compute_dtype(torch)
    dtype_kwarg = resolve_model_dtype_kwarg(getattr(transformers, "__version__", "4.46.0"))

    print(f"Loading model '{args.model_name}' (cuda={use_cuda}, dtype={torch_dtype})...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        device_map="auto" if use_cuda else None,
        **{dtype_kwarg: torch_dtype},
    )

    if args.adapter_path:
        print(f"Loading LoRA adapter from '{args.adapter_path}'...")
        model = PeftModel.from_pretrained(model, args.adapter_path)

    model.eval()
    try:
        input_device = next(model.parameters()).device
    except StopIteration:
        input_device = getattr(model, "device", "cpu")

    per_sample_results: list[dict[str, Any]] = []
    print("\nStarting evaluation...")
    for idx, sample in enumerate(tqdm(samples)):
        puzzle = sample["puzzle"]
        prompt = sample["prompt"]

        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(input_device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        prompt_len = inputs["input_ids"].shape[1]
        completion = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)

        result = evaluate_completion(puzzle, completion)
        per_sample_results.append(result)

        if idx < 3:
            print(f"\n--- Sample {idx + 1} ---")
            print("Prompt Puzzle:")
            print(Sudoku4x4.print_board(puzzle))
            print("\nModel Completion:")
            print(completion)
            print("-" * 40)
            print(
                f"Format Valid: {result['format_valid']} | Clues Match: {result['clues_match']} "
                f"| Rules Met: {result['rules_met']} | Perfect: {result['correct']}"
            )
            if result["has_think_block"]:
                print(
                    f"Think Length: {result['think_length']} chars | "
                    f"Backtracking: {result['backtracking_detected']}"
                )
            print("=" * 60)

    summary = summarize_results(per_sample_results)
    total = summary["total_samples"]
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 50)
    print(f"Total Evaluated Samples: {total}")
    print(
        f"Format Success Rate:     {summary['format_success_rate']:.2%} "
        f"({summary['format_successes']}/{total})"
    )
    print(
        f"Clues Match Rate:        {summary['clues_match_rate']:.2%} "
        f"({summary['clues_matched']}/{total})"
    )
    print(
        f"Rules Satisfaction Rate: {summary['rules_satisfaction_rate']:.2%} "
        f"({summary['rules_satisfied']}/{total})"
    )
    print(
        f"Fully Correct Solved:    {summary['accuracy']:.2%} ({summary['fully_correct']}/{total})"
    )
    print("-" * 50)
    print(f"Think Blocks Found:      {summary['think_blocks_found']}/{total}")
    if summary["think_blocks_found"] > 0:
        print(f"Avg Think Length:        {summary['avg_think_length']:.1f} chars")
        print(
            f"Backtracking Rate:       {summary['backtracking_rate']:.2%} "
            f"({summary['backtracking_count']}/{summary['think_blocks_found']})"
        )
    print("=" * 50)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": summary, "samples": per_sample_results}
        args.output_json.write_text(
            json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8", newline="\n"
        )
        print(f"Saved evaluation results to {args.output_json}")


if __name__ == "__main__":
    main()
