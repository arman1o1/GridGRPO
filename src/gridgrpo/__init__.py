"""GridGRPO: GRPO reinforcement learning pipeline for 4x4 Sudoku logic puzzles."""

from __future__ import annotations

from gridgrpo.evaluate import (
    check_clues_match,
    check_sudoku_rules,
    detect_backtracking,
    evaluate_completion,
    extract_think_block,
    summarize_results,
)
from gridgrpo.reward_functions import (
    clue_reward,
    combine_rewards,
    correctness_reward,
    format_reward,
    parse_grid,
    parse_puzzle_from_prompt,
    sudoku_rules_reward,
    think_length_reward,
)
from gridgrpo.sudoku_generator import (
    Board,
    Sudoku4x4,
    board_key,
    create_sudoku_prompt,
    generate_dataset,
    generate_train_val_splits,
)

__version__ = "0.2.0"

__all__ = [
    "Board",
    "Sudoku4x4",
    "__version__",
    "board_key",
    "check_clues_match",
    "check_sudoku_rules",
    "clue_reward",
    "combine_rewards",
    "correctness_reward",
    "create_sudoku_prompt",
    "detect_backtracking",
    "evaluate_completion",
    "extract_think_block",
    "format_reward",
    "generate_dataset",
    "generate_train_val_splits",
    "parse_grid",
    "parse_puzzle_from_prompt",
    "sudoku_rules_reward",
    "summarize_results",
    "think_length_reward",
]
