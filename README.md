# GridGRPO: GRPO-based Reasoner for Logic Games

[![CI](https://github.com/arman1o1/GridGRPO/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/GridGRPO/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

GridGRPO is a reinforcement learning pipeline for training small language models to solve 4x4 Sudoku logic puzzles using Group Relative Policy Optimization (GRPO). Completions are scored on `<think>`/`<grid>` formatting, clue preservation, row/column/2x2 box constraints, full-solve correctness, and reasoning length.

## Project Structure

```text
GridGRPO/
├── .github/workflows/ci.yml        # Ruff lint/format + pytest matrix (Python 3.10-3.12)
├── notebooks/
│   └── demo.ipynb                  # Interactive walkthrough of puzzle generation and rewards
├── src/gridgrpo/
│   ├── __init__.py                 # Public package exports
│   ├── sudoku_generator.py         # 4x4 Sudoku generator, solver, validator, and split CLI
│   ├── reward_functions.py         # GRPO format, clue, rules, correctness, and think rewards
│   ├── train.py                    # GRPOTrainer + LoRA/QLoRA training CLI
│   └── evaluate.py                 # Model evaluation, metrics aggregation, and backtracking CLI
├── tests/                          # Unit and CLI smoke tests (CPU-only, no model downloads)
├── LICENSE                         # MIT License
└── pyproject.toml                  # Package metadata, optional extras, and CLI entrypoints
```

## Installation

The core puzzle generator, verifier, and reward functions have zero external runtime dependencies. Install only what you need:

```bash
# Core package + dev/test tools (CPU-only)
pip install -e ".[dev]"

# Full training and evaluation stack (PyTorch, Transformers, TRL, PEFT, BitsAndBytes)
pip install -e ".[train]"
```

## Usage

### 1. Generate Leakage-Free Train/Val Datasets

Generate uniquely solvable 4x4 Sudoku train and validation splits with zero puzzle overlap:

```bash
gridgrpo-generate --train-size 1000 --val-size 200 --min-masked 4 --max-masked 7 --seed 42 --output-dir data
```

### 2. Train with GRPO

Fine-tune a base model (default: `Qwen/Qwen2.5-1.5B-Instruct`) using `GRPOTrainer` and LoRA (with optional 4-bit NF4 quantization):

```bash
gridgrpo-train --quantize --epochs 3 --group-size 8 --output-dir ./results/sudoku_grpo
```

Run a quick 2-sample sanity check with `--dry-run`:

```bash
gridgrpo-train --quantize --dry-run
```

### 3. Evaluate the Model

Evaluate format compliance, clue preservation, Sudoku rule satisfaction, full-solve accuracy, and backtracking cues (optionally saving structured JSON metrics):

```bash
gridgrpo-eval \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --adapter-path ./results/sudoku_grpo \
  --test-data data/sudoku_val.json \
  --num-samples 50 \
  --output-json results/eval_metrics.json
```

## Development & Testing

```bash
ruff check src tests
ruff format --check src tests
pytest -v
```

## License

MIT License. See [LICENSE](LICENSE) for details.
