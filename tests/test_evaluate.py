"""Tests for evaluation helpers, backtracking detection, and result aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gridgrpo.evaluate import (
    check_clues_match,
    check_sudoku_rules,
    detect_backtracking,
    evaluate_completion,
    extract_think_block,
    summarize_results,
)
from gridgrpo.evaluate import main as evaluate_main

VALID_SOLUTION = [
    [1, 2, 3, 4],
    [3, 4, 1, 2],
    [4, 1, 2, 3],
    [2, 3, 4, 1],
]
SAMPLE_PUZZLE = [
    [1, 0, 3, 0],
    [3, 4, 0, 2],
    [0, 1, 2, 3],
    [2, 3, 4, 0],
]


def test_check_sudoku_rules_and_clues() -> None:
    assert check_sudoku_rules(VALID_SOLUTION) is True
    assert check_clues_match(VALID_SOLUTION, SAMPLE_PUZZLE) is True

    bad_grid = [row[:] for row in VALID_SOLUTION]
    bad_grid[0][0] = 2
    assert check_sudoku_rules(bad_grid) is False
    assert check_clues_match(bad_grid, SAMPLE_PUZZLE) is False


def test_detect_backtracking_and_think_extraction() -> None:
    completion = (
        "<think>Place 2 at (0,1). Wait, no, let's backtrack and place 3.</think><grid>[]</grid>"
    )
    think = extract_think_block(completion)
    assert "backtrack" in think
    assert detect_backtracking(think) is True
    assert detect_backtracking("Row 1 has 1, 2, 3, so the missing cell is 4.") is False


def test_evaluate_completion_and_summarize_results() -> None:
    good = (
        "<think>Wait, let's check row 1 carefully before placing 2 and 4.</think>"
        f"<grid>{json.dumps(VALID_SOLUTION)}</grid>"
    )
    bad = "<think>Direct solve.</think><grid>not-a-grid</grid>"

    res_good = evaluate_completion(SAMPLE_PUZZLE, good)
    res_bad = evaluate_completion(SAMPLE_PUZZLE, bad)

    assert res_good["correct"] is True
    assert res_good["backtracking_detected"] is True
    assert res_bad["format_valid"] is False
    assert res_bad["correct"] is False

    summary = summarize_results([res_good, res_bad])
    assert summary["total_samples"] == 2
    assert summary["format_success_rate"] == pytest.approx(0.5)
    assert summary["accuracy"] == pytest.approx(0.5)
    assert summary["think_blocks_found"] == 2
    assert summary["backtracking_rate"] == pytest.approx(0.5)


def test_summarize_results_handles_empty_input() -> None:
    summary = summarize_results([])
    assert summary["total_samples"] == 0
    assert summary["accuracy"] == 0.0
    assert summary["backtracking_rate"] == 0.0


def test_check_clues_match_rejects_malformed_shapes() -> None:
    assert check_clues_match([[1, 2], [3, 4]], SAMPLE_PUZZLE) is False
    assert check_clues_match(VALID_SOLUTION, [[1, 0, 3]]) is False


def test_evaluate_cli_guards_missing_and_empty_inputs(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        evaluate_main(["--test-data", str(tmp_path / "missing.json")])

    empty_file = tmp_path / "empty.json"
    empty_file.write_text("[]", encoding="utf-8")
    evaluate_main(["--test-data", str(empty_file), "--num-samples", "0"])

    with pytest.raises(SystemExit):
        evaluate_main(["--test-data", str(empty_file), "--num-samples", "-1"])
