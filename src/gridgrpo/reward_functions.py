"""GRPO reward functions and output parsers for 4x4 Sudoku completions."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from gridgrpo.sudoku_generator import Board, Sudoku4x4

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_GRID_BLOCK_RE = re.compile(r"<grid>(.*?)</grid>", re.DOTALL)
_ORDERED_TAGS_RE = re.compile(r"<think>.*?</think>.*?<grid>.*?</grid>", re.DOTALL)
_ROW_FALLBACK_RE = re.compile(r"\[\s*([1-4](?:\s*,\s*[1-4]){3})\s*\]")
_PROMPT_PUZZLE_RE = re.compile(r"Input Puzzle:\s*(\[.*?\]\])", re.DOTALL)


def _extract_text(item: Any) -> str:
    """Normalize plain strings or TRL chat-message lists to a single string."""
    if isinstance(item, str):
        return item
    if isinstance(item, list):
        parts: list[str] = []
        for message in item:
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                parts.append(message["content"])
        return "\n".join(parts)
    return str(item)


def parse_grid(completion: Any) -> Board | None:
    """Parse a valid 4x4 Sudoku grid from the final ``<grid>...</grid>`` block outside ``<think>``.

    Returns a 4x4 list of strict integers in ``1..4``, or ``None`` if parsing fails.
    """
    text = _extract_text(completion)
    text_outside_think = _THINK_BLOCK_RE.sub("", text)
    matches = _GRID_BLOCK_RE.findall(text_outside_think)
    if not matches:
        return None

    grid_content = matches[-1].strip()

    try:
        data = json.loads(grid_content)
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    else:
        return data if Sudoku4x4.has_valid_shape(data, allow_zero=False) else None

    rows = _ROW_FALLBACK_RE.findall(grid_content)
    if len(rows) == 4:
        validated = [[int(cell.strip()) for cell in row_str.split(",")] for row_str in rows]
        if Sudoku4x4.has_valid_shape(validated, allow_zero=False):
            return validated

    return None


def parse_puzzle_from_prompt(prompt: Any) -> Board | None:
    """Parse the 4x4 input puzzle grid from a prompt string or chat message list."""
    text = _extract_text(prompt)
    match = _PROMPT_PUZZLE_RE.search(text)
    if not match:
        return None

    try:
        data = json.loads(match.group(1).strip())
    except (json.JSONDecodeError, TypeError, ValueError):
        return None

    if Sudoku4x4.has_valid_shape(data, allow_zero=True):
        return data
    return None


def format_reward(
    prompts: Sequence[Any],
    completions: Sequence[Any],
    **kwargs: Any,
) -> list[float]:
    """Reward adherence to ``<think>...</think>`` followed by ``<grid>...</grid>``.

    - Properly ordered ``<think>...</think>`` and ``<grid>...</grid>`` tags: ``+0.5``
    - Valid parseable 4x4 grid inside ``<grid>...</grid>``: ``+0.5``
    """
    del kwargs
    rewards: list[float] = []
    for _prompt, completion in zip(prompts, completions, strict=True):
        text = _extract_text(completion)
        reward = 0.0
        if _ORDERED_TAGS_RE.search(text):
            reward += 0.5
        if parse_grid(text) is not None:
            reward += 0.5
        rewards.append(reward)
    return rewards


def clue_reward(
    prompts: Sequence[Any],
    completions: Sequence[Any],
    **kwargs: Any,
) -> list[float]:
    """Reward preserving the original non-zero puzzle clues (fraction in ``[0.0, 1.0]``)."""
    del kwargs
    rewards: list[float] = []
    for prompt, completion in zip(prompts, completions, strict=True):
        puzzle = parse_puzzle_from_prompt(prompt)
        parsed = parse_grid(completion)
        if puzzle is None or parsed is None:
            rewards.append(0.0)
            continue

        matching, total = Sudoku4x4.count_matching_clues(parsed, puzzle)
        rewards.append(1.0 if total == 0 else matching / total)
    return rewards


def sudoku_rules_reward(
    prompts: Sequence[Any],
    completions: Sequence[Any],
    **kwargs: Any,
) -> list[float]:
    """Reward fraction of the 12 Sudoku constraint groups satisfied (in ``[0.0, 1.0]``)."""
    del kwargs
    rewards: list[float] = []
    for _prompt, completion in zip(prompts, completions, strict=True):
        parsed = parse_grid(completion)
        if parsed is None:
            rewards.append(0.0)
            continue
        rewards.append(Sudoku4x4.count_satisfied_constraints(parsed) / 12.0)
    return rewards


def correctness_reward(
    prompts: Sequence[Any],
    completions: Sequence[Any],
    **kwargs: Any,
) -> list[float]:
    """Award a ``+2.0`` bonus for a completely valid, clue-consistent 4x4 Sudoku solve."""
    del kwargs
    rewards: list[float] = []
    for prompt, completion in zip(prompts, completions, strict=True):
        puzzle = parse_puzzle_from_prompt(prompt)
        parsed = parse_grid(completion)
        if puzzle is None or parsed is None:
            rewards.append(0.0)
            continue

        if Sudoku4x4.clues_match(parsed, puzzle) and Sudoku4x4.is_valid_grid(parsed):
            rewards.append(2.0)
        else:
            rewards.append(0.0)
    return rewards


def think_length_reward(
    prompts: Sequence[Any],
    completions: Sequence[Any],
    **kwargs: Any,
) -> list[float]:
    """Award ``+0.1`` when the ``<think>`` block length is between 80 and 800 characters."""
    del prompts, kwargs
    rewards: list[float] = []
    for completion in completions:
        text = _extract_text(completion)
        think_match = _THINK_BLOCK_RE.search(text)
        if think_match:
            think_len = len(think_match.group(1).strip())
            if 80 <= think_len <= 800:
                rewards.append(0.1)
                continue
        rewards.append(0.0)
    return rewards


def combine_rewards(
    prompts: Sequence[Any],
    completions: Sequence[Any],
    **kwargs: Any,
) -> list[float]:
    """Aggregate format, clue, rules, correctness, and think-length rewards."""
    fmt_res = format_reward(prompts, completions, **kwargs)
    clue_res = clue_reward(prompts, completions, **kwargs)
    rule_res = sudoku_rules_reward(prompts, completions, **kwargs)
    corr_res = correctness_reward(prompts, completions, **kwargs)
    think_res = think_length_reward(prompts, completions, **kwargs)

    return [
        f + cl + ru + co + th
        for f, cl, ru, co, th in zip(fmt_res, clue_res, rule_res, corr_res, think_res, strict=True)
    ]
