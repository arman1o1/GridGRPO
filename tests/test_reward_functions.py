"""Tests for GRPO reward functions and output parsers."""

from __future__ import annotations

import json

import pytest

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
from gridgrpo.sudoku_generator import create_sudoku_prompt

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


def test_parse_grid_valid_json_and_regex_fallback() -> None:
    completion = f"<think>Reasoning</think><grid>{json.dumps(VALID_SOLUTION)}</grid>"
    assert parse_grid(completion) == VALID_SOLUTION

    non_json_grid = (
        "<think>Reasoning</think>"
        "<grid>\n[1, 2, 3, 4]\n[3, 4, 1, 2]\n[4, 1, 2, 3]\n[2, 3, 4, 1]\n</grid>"
    )
    assert parse_grid(non_json_grid) == VALID_SOLUTION


def test_parse_grid_ignores_grid_inside_think_and_takes_last_grid() -> None:
    completion = (
        "<think>Draft guess <grid>[[1,1,1,1],[1,1,1,1],[1,1,1,1],[1,1,1,1]]</grid></think>"
        f"<grid>{json.dumps(VALID_SOLUTION)}</grid>"
    )
    assert parse_grid(completion) == VALID_SOLUTION

    only_inside_think = f"<think><grid>{json.dumps(VALID_SOLUTION)}</grid></think>"
    assert parse_grid(only_inside_think) is None


def test_parse_grid_rejects_booleans_floats_and_out_of_range() -> None:
    bool_completion = "<grid>[[true, 2, 3, 4], [3, 4, 1, 2], [4, 1, 2, 3], [2, 3, 4, 1]]</grid>"
    float_completion = "<grid>[[1.9, 2, 3, 4], [3, 4, 1, 2], [4, 1, 2, 3], [2, 3, 4, 1]]</grid>"
    zero_completion = "<grid>[[0, 2, 3, 4], [3, 4, 1, 2], [4, 1, 2, 3], [2, 3, 4, 1]]</grid>"

    assert parse_grid(bool_completion) is None
    assert parse_grid(float_completion) is None
    assert parse_grid(zero_completion) is None


def test_parse_puzzle_from_prompt() -> None:
    prompt = create_sudoku_prompt(SAMPLE_PUZZLE)
    assert parse_puzzle_from_prompt(prompt) == SAMPLE_PUZZLE
    assert parse_puzzle_from_prompt("No puzzle here") is None


def test_format_reward_enforces_tag_order() -> None:
    prompt = create_sudoku_prompt(SAMPLE_PUZZLE)
    reversed_tags = "</think><think></grid><grid>"
    grid_before_think = f"<grid>{json.dumps(VALID_SOLUTION)}</grid><think>late</think>"
    proper = f"<think>ok</think><grid>{json.dumps(VALID_SOLUTION)}</grid>"

    assert format_reward([prompt], [reversed_tags]) == [0.0]
    # Grid parses (+0.5) even when tag order is wrong (+0.0)
    assert format_reward([prompt], [grid_before_think]) == [0.5]
    assert format_reward([prompt], [proper]) == [1.0]


def test_rewards_for_perfect_and_broken_completions() -> None:
    prompt = create_sudoku_prompt(SAMPLE_PUZZLE)
    think_body = (
        "We check each row, column, and 2x2 subgrid carefully to deduce the missing cells uniquely."
    )
    perfect = f"<think>{think_body}</think>\n<grid>{json.dumps(VALID_SOLUTION)}</grid>"

    assert format_reward([prompt], [perfect]) == [1.0]
    assert clue_reward([prompt], [perfect]) == [1.0]
    assert sudoku_rules_reward([prompt], [perfect]) == [1.0]
    assert correctness_reward([prompt], [perfect]) == [2.0]
    assert think_length_reward([prompt], [perfect]) == [0.1]
    assert combine_rewards([prompt], [perfect])[0] == pytest.approx(5.1)

    broken = [row[:] for row in VALID_SOLUTION]
    broken[0] = [1, 1, 3, 4]
    broken_completion = f"<think>short</think><grid>{json.dumps(broken)}</grid>"

    assert format_reward([prompt], [broken_completion]) == [1.0]
    assert clue_reward([prompt], [broken_completion]) == [1.0]
    assert sudoku_rules_reward([prompt], [broken_completion])[0] < 1.0
    assert correctness_reward([prompt], [broken_completion]) == [0.0]
    assert think_length_reward([prompt], [broken_completion]) == [0.0]


def test_rewards_support_trl_chat_message_format() -> None:
    prompt_msg = [{"role": "user", "content": create_sudoku_prompt(SAMPLE_PUZZLE)}]
    think_body = (
        "Checking row 1, col 2, and box 1 constraints step by step to find the unique solution."
    )
    completion_msg = [
        {
            "role": "assistant",
            "content": f"<think>{think_body}</think><grid>{json.dumps(VALID_SOLUTION)}</grid>",
        }
    ]
    assert combine_rewards([prompt_msg], [completion_msg])[0] == pytest.approx(5.1)


def test_parse_grid_does_not_fallback_on_valid_json_with_wrong_shape() -> None:
    five_row_json = (
        "<think>Reasoning</think>"
        "<grid>[[1, 2, 3, 4], [3, 4, 1, 2], [4, 1, 2, 3], [2, 3, 4, 1], [0, 0, 0, 0]]</grid>"
    )
    assert parse_grid(five_row_json) is None


def test_think_length_boundaries_and_strict_zip() -> None:
    prompt = create_sudoku_prompt(SAMPLE_PUZZLE)
    assert think_length_reward([prompt], [f"<think>{'a' * 79}</think>"]) == [0.0]
    assert think_length_reward([prompt], [f"<think>{'a' * 80}</think>"]) == [0.1]
    assert think_length_reward([prompt], [f"<think>{'a' * 800}</think>"]) == [0.1]
    assert think_length_reward([prompt], [f"<think>{'a' * 801}</think>"]) == [0.0]

    with pytest.raises(ValueError):
        format_reward([prompt, prompt], ["<think>ok</think>"])
