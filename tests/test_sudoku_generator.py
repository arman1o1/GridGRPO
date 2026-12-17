"""Tests for 4x4 Sudoku generation, solving, validation, and split isolation."""

from __future__ import annotations

import random

import pytest

from gridgrpo.sudoku_generator import (
    Sudoku4x4,
    board_key,
    create_sudoku_prompt,
    generate_dataset,
    generate_train_val_splits,
)


def test_generate_completed_board_is_valid() -> None:
    rng = random.Random(123)
    for _ in range(25):
        board = Sudoku4x4.generate_completed_board(rng=rng)
        assert Sudoku4x4.is_valid_grid(board)
        assert Sudoku4x4.count_satisfied_constraints(board) == 12


def test_generate_puzzle_has_unique_solution_and_solves_back() -> None:
    rng = random.Random(7)
    completed = Sudoku4x4.generate_completed_board(rng=rng)
    puzzle = Sudoku4x4.generate_puzzle(completed, num_masked=6, rng=rng)

    assert Sudoku4x4.count_solutions(puzzle, limit=2) == 1
    assert Sudoku4x4.clues_match(completed, puzzle)

    solved = [row[:] for row in puzzle]
    assert Sudoku4x4.solve(solved) is True
    assert solved == completed


def test_generate_puzzle_validates_mask_bounds() -> None:
    completed = Sudoku4x4.generate_completed_board(rng=random.Random(1))
    with pytest.raises(ValueError, match="num_masked"):
        Sudoku4x4.generate_puzzle(completed, num_masked=-1)
    with pytest.raises(ValueError, match="num_masked"):
        Sudoku4x4.generate_puzzle(completed, num_masked=13)


def test_generate_dataset_reports_exact_num_clues_even_on_fallback() -> None:
    # Requesting 12 masked cells often falls back to fewer masked cells;
    # num_clues must always equal the actual count of non-zero cells in puzzle.
    dataset = generate_dataset(20, min_masked=10, max_masked=12, seed=99)
    assert len(dataset) == 20
    for item in dataset:
        actual_clues = sum(cell != 0 for row in item["puzzle"] for cell in row)
        assert item["num_clues"] == actual_clues
        assert Sudoku4x4.count_solutions(item["puzzle"], limit=2) == 1
        assert Sudoku4x4.is_valid_grid(item["solution"])


def test_generate_train_val_splits_are_deterministic_and_leakage_free() -> None:
    train_a, val_a = generate_train_val_splits(train_size=40, val_size=20, seed=42)
    train_b, val_b = generate_train_val_splits(train_size=40, val_size=20, seed=42)

    assert train_a == train_b
    assert val_a == val_b

    train_keys = {board_key(item["puzzle"]) for item in train_a}
    val_keys = {board_key(item["puzzle"]) for item in val_a}

    assert len(train_keys) == 40
    assert len(val_keys) == 20
    assert train_keys.isdisjoint(val_keys)


def test_print_board_and_prompt_formatting() -> None:
    puzzle = [
        [1, 0, 3, 4],
        [3, 4, 1, 2],
        [4, 1, 2, 3],
        [2, 3, 4, 1],
    ]
    rendered = Sudoku4x4.print_board(puzzle)
    assert "." in rendered
    assert "|" in rendered
    assert "-----------" in rendered

    prompt = create_sudoku_prompt(puzzle)
    assert "Input Puzzle:" in prompt
    assert "<think>...</think>" in prompt
    assert "<grid>...</grid>" in prompt


def test_has_valid_shape_rejects_booleans_and_floats() -> None:
    bad_bool = [
        [True, 2, 3, 4],
        [3, 4, 1, 2],
        [4, 1, 2, 3],
        [2, 3, 4, 1],
    ]
    bad_float = [
        [1.5, 2, 3, 4],
        [3, 4, 1, 2],
        [4, 1, 2, 3],
        [2, 3, 4, 1],
    ]
    assert Sudoku4x4.has_valid_shape(bad_bool) is False
    assert Sudoku4x4.has_valid_shape(bad_float) is False


def test_generate_puzzle_validates_completed_board_and_zero_masked() -> None:
    invalid_board = [[1, 1, 3, 4], [3, 4, 1, 2], [4, 1, 2, 3], [2, 3, 4, 1]]
    with pytest.raises(ValueError, match="completed_board"):
        Sudoku4x4.generate_puzzle(invalid_board, num_masked=4)

    completed = Sudoku4x4.generate_completed_board(rng=random.Random(5))
    puzzle = Sudoku4x4.generate_puzzle(completed, num_masked=0, rng=random.Random(5))
    assert puzzle == completed
    assert puzzle is not completed
