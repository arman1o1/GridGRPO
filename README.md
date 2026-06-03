# GridGRPO: GRPO-based Reasoner for Logic Games

GridGRPO is a reinforcement learning pipeline designed to train small language models to solve 4x4 Sudoku logic puzzles using Group Relative Policy Optimization (GRPO). By scoring completions on format compliance, clue alignment, and grid rules, the pipeline guides model behavior toward generating valid solutions accompanied by reasoning traces.

## Project Structure

```text
GridGRPO/
├── data/                       # Contains generated train/val datasets (ignored by git)
├── notebooks/
│   └── demo.ipynb              # Walkthrough of puzzle generation and reward calculations
├── src/
│   ├── evaluate.py             # Script to evaluate model accuracy and backtracking cues
│   ├── reward_functions.py     # Definitions for GRPO formatting and rules rewards
│   ├── sudoku_generator.py     # 4x4 Sudoku board generator and solver logic
│   └── train.py                # Main training entry point using GRPOTrainer and PEFT
├── .gitignore                  # Git exclusion rules
└── README.md                   # Project documentation
```

## Setup and Installation

Create a virtual environment and install the required dependencies:

```bash
# Initialize virtual environment
python -m venv venv
venv\Scripts\activate

# Install required packages
pip install torch transformers peft datasets trl accelerate bitsandbytes tqdm
```

## Running the Project

Follow these steps to generate data, train the model, and evaluate performance:

### 1. Generate Dataset
Generate the 4x4 Sudoku train and validation boards ensuring unique solvability:
```bash
python src/sudoku_generator.py
```

### 2. Train the Model
Train the model (e.g. Qwen/Qwen2.5-1.5B-Instruct) using GRPO training with optional 4-bit quantization:
```bash
python src/train.py --quantize --epochs 3
```

### 3. Evaluate the Model
Evaluate the accuracy, format rate, and backtracking self-corrections on the test puzzles:
```bash
python src/evaluate.py --model_name Qwen/Qwen2.5-1.5B-Instruct --adapter_path ./results/sudoku_grpo
```

## Testing

Run unit tests for the reward functions calculation:
```bash
python -m py_compile src/sudoku_generator.py src/reward_functions.py src/train.py src/evaluate.py
```
