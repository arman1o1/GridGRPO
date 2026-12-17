"""4x4 Sudoku puzzle generation, solving, validation, and dataset utilities."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

Board = list[list[int]]
BoardKey = tuple[tuple[int, ...], ...]

_VALID_DIGITS = frozenset({1, 2, 3, 4})
_BOX_ORIGINS: tuple[tuple[int, int], ...] = ((0, 0), (0, 2), (2, 0), (2, 2))


def _is_strict_int(value: Any) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def board_key(board: Board) -> BoardKey:
    """Return a hashable canonical tuple representation of a board."""
    return tuple(tuple(row) for row in board)


class Sudoku4x4:
    """Utility methods for generating, solving, and validating 4x4 Sudoku boards.

    Cells are ``0`` (empty) or ``1``-``4``. Subgrids are 2x2.
    """

    GRID_SIZE: int = 4
    BOX_SIZE: int = 2
    MIN_CLUES: int = 4
    MAX_MASKED: int = 12

    @staticmethod
    def print_board(board: Board) -> str:
        """Format a 4x4 board as a readable ASCII grid."""
        lines: list[str] = []
        for i, row in enumerate(board):
            if i > 0 and i % 2 == 0:
                lines.append("-" * 11)
            row_str: list[str] = []
            for j, val in enumerate(row):
                if j > 0 and j % 2 == 0:
                    row_str.append("|")
                row_str.append(str(val) if val != 0 else ".")
            lines.append(" ".join(row_str))
        return "\n".join(lines)

    @staticmethod
    def is_valid(board: Board, row: int, col: int, num: int) -> bool:
        """Check whether placing ``num`` at ``board[row][col]`` satisfies all constraints."""
        if not (1 <= num <= 4):
            return False

        for c in range(4):
            if board[row][c] == num:
                return False

        for r in range(4):
            if board[r][col] == num:
                return False

        start_row, start_col = 2 * (row // 2), 2 * (col // 2)
        for r in range(start_row, start_row + 2):
            for c in range(start_col, start_col + 2):
                if board[r][c] == num:
                    return False

        return True

    @staticmethod
    def has_valid_shape(board: Any, *, allow_zero: bool = False) -> bool:
        """Check that ``board`` is a 4x4 list of strict integers in valid range."""
        if not isinstance(board, list) or len(board) != 4:
            return False
        low = 0 if allow_zero else 1
        for row in board:
            if not isinstance(row, list) or len(row) != 4:
                return False
            for val in row:
                if not _is_strict_int(val) or not (low <= val <= 4):
                    return False
        return True

    @staticmethod
    def count_satisfied_constraints(board: Board) -> int:
        """Count how many of the 12 groups (4 rows, 4 cols, 4 boxes) contain {1, 2, 3, 4}."""
        if not Sudoku4x4.has_valid_shape(board, allow_zero=False):
            return 0

        satisfied = 0
        for r in range(4):
            if set(board[r]) == _VALID_DIGITS:
                satisfied += 1

        for c in range(4):
            if {board[r][c] for r in range(4)} == _VALID_DIGITS:
                satisfied += 1

        for start_row, start_col in _BOX_ORIGINS:
            box_vals = {
                board[r][c]
                for r in range(start_row, start_row + 2)
                for c in range(start_col, start_col + 2)
            }
            if box_vals == _VALID_DIGITS:
                satisfied += 1

        return satisfied

    @staticmethod
    def is_valid_grid(board: Board) -> bool:
        """Return True if ``board`` is a completely filled, valid 4x4 Sudoku solution."""
        return Sudoku4x4.count_satisfied_constraints(board) == 12

    @staticmethod
    def count_matching_clues(grid: Board, puzzle: Board) -> tuple[int, int]:
        """Return ``(matching_clues, total_clues)`` comparing a candidate grid against a puzzle."""
        matching = 0
        total = 0
        for r in range(4):
            for c in range(4):
                if puzzle[r][c] != 0:
                    total += 1
                    if grid[r][c] == puzzle[r][c]:
                        matching += 1
        return matching, total

    @staticmethod
    def clues_match(grid: Board, puzzle: Board) -> bool:
        """Return True if all non-zero clues in ``puzzle`` match ``grid``."""
        matching, total = Sudoku4x4.count_matching_clues(grid, puzzle)
        return matching == total

    @staticmethod
    def solve(board: Board) -> bool:
        """Solve a 4x4 Sudoku board in-place using backtracking. Returns True if solved."""
        for r in range(4):
            for c in range(4):
                if board[r][c] == 0:
                    for num in range(1, 5):
                        if Sudoku4x4.is_valid(board, r, c, num):
                            board[r][c] = num
                            if Sudoku4x4.solve(board):
                                return True
                            board[r][c] = 0
                    return False
        return True

    @staticmethod
    def count_solutions(board: Board, limit: int = 2) -> int:
        """Count solutions up to ``limit`` without mutating ``board``."""
        solutions_count = 0

        def backtrack(b: Board) -> None:
            nonlocal solutions_count
            if solutions_count >= limit:
                return

            for r in range(4):
                for c in range(4):
                    if b[r][c] == 0:
                        for num in range(1, 5):
                            if Sudoku4x4.is_valid(b, r, c, num):
                                b[r][c] = num
                                backtrack(b)
                                b[r][c] = 0
                                if solutions_count >= limit:
                                    return
                        return
            solutions_count += 1

        board_copy = [row[:] for row in board]
        backtrack(board_copy)
        return solutions_count

    @staticmethod
    def generate_completed_board(rng: random.Random | None = None) -> Board:
        """Generate a random completed, valid 4x4 Sudoku board."""
        generator = rng if rng is not None else random
        board: Board = [[0] * 4 for _ in range(4)]

        def fill_board(b: Board) -> bool:
            for r in range(4):
                for c in range(4):
                    if b[r][c] == 0:
                        numbers = [1, 2, 3, 4]
                        generator.shuffle(numbers)
                        for num in numbers:
                            if Sudoku4x4.is_valid(b, r, c, num):
                                b[r][c] = num
                                if fill_board(b):
                                    return True
                                b[r][c] = 0
                        return False
            return True

        fill_board(board)
        return board

    @staticmethod
    def generate_puzzle(
        completed_board: Board,
        num_masked: int,
        rng: random.Random | None = None,
        max_attempts: int = 100,
    ) -> Board:
        """Mask up to ``num_masked`` cells while preserving a unique solution."""
        if not Sudoku4x4.is_valid_grid(completed_board):
            raise ValueError("completed_board must be a valid completed 4x4 Sudoku grid.")
        if not (0 <= num_masked <= Sudoku4x4.MAX_MASKED):
            raise ValueError(
                f"num_masked must be between 0 and {Sudoku4x4.MAX_MASKED}, got {num_masked}."
            )
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}.")

        generator = rng if rng is not None else random
        best_puzzle = [row[:] for row in completed_board]
        best_masked = 0

        for _ in range(max_attempts):
            puzzle = [row[:] for row in completed_board]
            coords = [(r, c) for r in range(4) for c in range(4)]
            generator.shuffle(coords)

            masked = 0
            for r, c in coords:
                if masked >= num_masked:
                    break
                saved = puzzle[r][c]
                puzzle[r][c] = 0
                if Sudoku4x4.count_solutions(puzzle, limit=2) == 1:
                    masked += 1
                else:
                    puzzle[r][c] = saved

            if masked == num_masked:
                return puzzle

            if masked > best_masked:
                best_masked = masked
                best_puzzle = puzzle

        return best_puzzle


def create_sudoku_prompt(puzzle: Board) -> str:
    """Format the LLM solver prompt for a 4x4 Sudoku puzzle."""
    puzzle_str = json.dumps(puzzle)
    return (
        "Solve this 4x4 Sudoku puzzle. Empty cells are represented by 0.\n\n"
        f"Input Puzzle:\n{puzzle_str}\n\n"
        "You must think step-by-step inside <think>...</think> tags, analyzing rows, columns, and 2x2 boxes.\n"
        "Then, output the final fully completed grid inside <grid>...</grid> tags as a nested JSON list format "
        "(e.g. [[1,2,3,4],[3,4,1,2],[4,1,2,3],[2,3,4,1]])."
    )


def generate_dataset(
    num_samples: int,
    min_masked: int = 4,
    max_masked: int = 7,
    *,
    seed: int | None = None,
    rng: random.Random | None = None,
    exclude_puzzles: set[BoardKey] | None = None,
    unique_puzzles: bool = True,
) -> list[dict[str, Any]]:
    """Generate a dataset of uniquely solvable 4x4 Sudoku puzzles and prompts."""
    if num_samples < 0:
        raise ValueError(f"num_samples must be >= 0, got {num_samples}.")
    if not (0 <= min_masked <= max_masked <= Sudoku4x4.MAX_MASKED):
        raise ValueError(
            f"Expected 0 <= min_masked <= max_masked <= {Sudoku4x4.MAX_MASKED}, "
            f"got min_masked={min_masked}, max_masked={max_masked}."
        )

    generator = (
        rng if rng is not None else (random.Random(seed) if seed is not None else random.Random())
    )
    blocked: set[BoardKey] = set(exclude_puzzles) if exclude_puzzles else set()
    seen: set[BoardKey] = set()
    dataset: list[dict[str, Any]] = []

    max_retries_per_sample = 200
    for _ in range(num_samples):
        puzzle: Board | None = None
        completed: Board | None = None

        for _ in range(max_retries_per_sample):
            candidate_completed = Sudoku4x4.generate_completed_board(rng=generator)
            num_masked = generator.randint(min_masked, max_masked)
            candidate_puzzle = Sudoku4x4.generate_puzzle(
                candidate_completed, num_masked, rng=generator
            )
            key = board_key(candidate_puzzle)
            if key in blocked or (unique_puzzles and key in seen):
                continue
            puzzle = candidate_puzzle
            completed = candidate_completed
            seen.add(key)
            break

        if puzzle is None or completed is None:
            raise RuntimeError(
                f"Unable to generate {num_samples} unique non-overlapping puzzles "
                f"after {max_retries_per_sample} retries (generated {len(dataset)})."
            )

        actual_clues = sum(cell != 0 for row in puzzle for cell in row)
        dataset.append(
            {
                "puzzle": puzzle,
                "solution": completed,
                "prompt": create_sudoku_prompt(puzzle),
                "target": f"<grid>{json.dumps(completed)}</grid>",
                "num_clues": actual_clues,
            }
        )

    return dataset


def generate_train_val_splits(
    train_size: int = 1000,
    val_size: int = 200,
    min_masked: int = 4,
    max_masked: int = 7,
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate deterministic train and validation datasets with zero puzzle overlap."""
    rng = random.Random(seed)
    train_data = generate_dataset(
        train_size,
        min_masked=min_masked,
        max_masked=max_masked,
        rng=rng,
        unique_puzzles=True,
    )
    train_keys = {board_key(item["puzzle"]) for item in train_data}
    val_data = generate_dataset(
        val_size,
        min_masked=min_masked,
        max_masked=max_masked,
        rng=rng,
        exclude_puzzles=train_keys,
        unique_puzzles=True,
    )
    return train_data, val_data


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for dataset generation."""
    parser = argparse.ArgumentParser(
        description="Generate uniquely solvable 4x4 Sudoku train and validation splits."
    )
    parser.add_argument(
        "--train-size",
        "--train_size",
        type=int,
        default=1000,
        help="Number of training puzzles to generate.",
    )
    parser.add_argument(
        "--val-size",
        "--val_size",
        type=int,
        default=200,
        help="Number of validation puzzles to generate.",
    )
    parser.add_argument(
        "--min-masked",
        "--min_masked",
        type=int,
        default=4,
        help="Minimum number of masked cells per puzzle.",
    )
    parser.add_argument(
        "--max-masked",
        "--max_masked",
        type=int,
        default=7,
        help="Maximum number of masked cells per puzzle.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible generation.",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        type=Path,
        default=Path("data"),
        help="Directory where sudoku_train.json and sudoku_val.json will be written.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for generating 4x4 Sudoku train and validation datasets."""
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating train and validation datasets...")
    train_data, val_data = generate_train_val_splits(
        train_size=args.train_size,
        val_size=args.val_size,
        min_masked=args.min_masked,
        max_masked=args.max_masked,
        seed=args.seed,
    )

    train_path = args.output_dir / "sudoku_train.json"
    val_path = args.output_dir / "sudoku_val.json"

    train_path.write_text(
        json.dumps(train_data, indent=2, allow_nan=False), encoding="utf-8", newline="\n"
    )
    val_path.write_text(
        json.dumps(val_data, indent=2, allow_nan=False), encoding="utf-8", newline="\n"
    )

    print(
        f"Generated {len(train_data)} train samples ({train_path}) "
        f"and {len(val_data)} val samples ({val_path})."
    )

    if train_data:
        sample = train_data[0]
        print("\n--- Sample Puzzle ---")
        print("Clues Grid:")
        print(Sudoku4x4.print_board(sample["puzzle"]))
        print("\nSolution Grid:")
        print(Sudoku4x4.print_board(sample["solution"]))


if __name__ == "__main__":
    main()
