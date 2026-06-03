import re
import json
from typing import List, Optional

def parse_grid(completion: str) -> Optional[List[List[int]]]:
    """
    Robustly parses the 4x4 Sudoku grid from the model output.
    Looks for the <grid>...</grid> block and parses it.
    """
    grid_match = re.search(r'<grid>(.*?)</grid>', completion, re.DOTALL)
    if not grid_match:
        return None
    grid_content = grid_match.group(1).strip()
    
    # Try parsing as JSON list
    try:
        data = json.loads(grid_content)
        if isinstance(data, list) and len(data) == 4 and all(isinstance(row, list) and len(row) == 4 for row in data):
            validated = []
            for row in data:
                validated_row = []
                for val in row:
                    val_int = int(val)
                    if val_int < 1 or val_int > 4:
                        return None
                    validated_row.append(val_int)
                validated.append(validated_row)
            return validated
    except Exception:
        pass
        
    # Fallback: extract bracketed lists of numbers using regex
    try:
        rows = re.findall(r'\[\s*([0-9\s,\.]+?)\s*\]', grid_content)
        if len(rows) == 4:
            validated = []
            for row_str in rows:
                nums = [int(float(x.strip())) for x in row_str.split(',') if x.strip()]
                if len(nums) == 4 and all(1 <= x <= 4 for x in nums):
                    validated.append(nums)
                else:
                    return None
            if len(validated) == 4:
                return validated
    except Exception:
        pass
        
    return None


def parse_puzzle_from_prompt(prompt: str) -> Optional[List[List[int]]]:
    """Parses the input puzzle grid from the prompt string."""
    match = re.search(r'Input Puzzle:\s*(\[.*?\]\])', prompt, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except Exception:
            pass
    return None


def format_reward(prompts: List[str], completions: List[str], **kwargs) -> List[float]:
    """
    Rewards the model for adhering to formatting instructions.
    - Presence of <think>...</think> and <grid>...</grid> tags (+0.5)
    - Successful parsing of the grid (+0.5)
    """
    rewards = []
    for prompt, completion in zip(prompts, completions):
        reward = 0.0
        
        # Check tag structure
        has_think = "<think>" in completion and "</think>" in completion
        has_grid = "<grid>" in completion and "</grid>" in completion
        
        if has_think and has_grid:
            reward += 0.5
            
        # Check if grid parsed successfully
        parsed = parse_grid(completion)
        if parsed is not None:
            reward += 0.5
            
        rewards.append(reward)
    return rewards


def clue_reward(prompts: List[str], completions: List[str], **kwargs) -> List[float]:
    """
    Rewards matching clue cells (non-zero numbers from the prompt grid).
    Score = fraction of clue cells that are correct in the final grid.
    """
    rewards = []
    for prompt, completion in zip(prompts, completions):
        puzzle = parse_puzzle_from_prompt(prompt)
        parsed = parse_grid(completion)
        
        if puzzle is None or parsed is None:
            rewards.append(0.0)
            continue
            
        # Compare clue cells
        clue_cells = []
        matching_clues = 0
        for r in range(4):
            for c in range(4):
                if puzzle[r][c] != 0:
                    clue_cells.append((r, c))
                    if parsed[r][c] == puzzle[r][c]:
                        matching_clues += 1
                        
        if not clue_cells:
            rewards.append(1.0)  # No clues? (should not happen, but return max)
        else:
            rewards.append(matching_clues / len(clue_cells))
            
    return rewards


def sudoku_rules_reward(prompts: List[str], completions: List[str], **kwargs) -> List[float]:
    """
    Evaluates Sudoku constraints (rows, columns, boxes uniqueness).
    Reward = fraction of unique constraint sets satisfied (out of 12 total constraint groups).
    """
    rewards = []
    for prompt, completion in zip(prompts, completions):
        parsed = parse_grid(completion)
        if parsed is None:
            rewards.append(0.0)
            continue
            
        satisfied_constraints = 0
        
        # Check rows
        for r in range(4):
            if len(set(parsed[r])) == 4 and all(1 <= x <= 4 for x in parsed[r]):
                satisfied_constraints += 1
                
        # Check columns
        for c in range(4):
            col_vals = [parsed[r][c] for r in range(4)]
            if len(set(col_vals)) == 4 and all(1 <= x <= 4 for x in col_vals):
                satisfied_constraints += 1
                
        # Check 2x2 boxes
        boxes = [(0, 0), (0, 2), (2, 0), (2, 2)]
        for start_row, start_col in boxes:
            box_vals = []
            for r in range(start_row, start_row + 2):
                for c in range(start_col, start_col + 2):
                    box_vals.append(parsed[r][c])
            if len(set(box_vals)) == 4 and all(1 <= x <= 4 for x in box_vals):
                satisfied_constraints += 1
                
        # Scale score to [0.0, 1.0]
        rewards.append(satisfied_constraints / 12.0)
        
    return rewards


def correctness_reward(prompts: List[str], completions: List[str], **kwargs) -> List[float]:
    """
    High reward bonus for a completely correct solve.
    Requires format check, rule check, and clue match to be 100% correct.
    """
    rewards = []
    for prompt, completion in zip(prompts, completions):
        puzzle = parse_puzzle_from_prompt(prompt)
        parsed = parse_grid(completion)
        
        if puzzle is None or parsed is None:
            rewards.append(0.0)
            continue
            
        # Verify clues match
        clues_ok = True
        for r in range(4):
            for c in range(4):
                if puzzle[r][c] != 0 and parsed[r][c] != puzzle[r][c]:
                    clues_ok = False
                    break
            if not clues_ok:
                break
                
        if not clues_ok:
            rewards.append(0.0)
            continue
            
        # Verify rules satisfied
        rules_ok = True
        
        # Row check
        for r in range(4):
            if len(set(parsed[r])) != 4:
                rules_ok = False
                break
                
        # Column check
        if rules_ok:
            for c in range(4):
                col_vals = [parsed[r][c] for r in range(4)]
                if len(set(col_vals)) != 4:
                    rules_ok = False
                    break
                    
        # Box check
        if rules_ok:
            boxes = [(0, 0), (0, 2), (2, 0), (2, 2)]
            for start_row, start_col in boxes:
                box_vals = []
                for r in range(start_row, start_row + 2):
                    for c in range(start_col, start_col + 2):
                        box_vals.append(parsed[r][c])
                if len(set(box_vals)) != 4:
                    rules_ok = False
                    break
                    
        if rules_ok:
            rewards.append(2.0)  # High bonus
        else:
            rewards.append(0.0)
            
    return rewards


def think_length_reward(prompts: List[str], completions: List[str], **kwargs) -> List[float]:
    """
    Encourages reasoning density by rewarding responses with think blocks of reasonable length.
    - Between 80 and 800 characters (+0.1)
    """
    rewards = []
    for completion in completions:
        think_match = re.search(r'<think>(.*?)</think>', completion, re.DOTALL)
        if think_match:
            think_len = len(think_match.group(1).strip())
            if 80 <= think_len <= 800:
                rewards.append(0.1)
                continue
        rewards.append(0.0)
    return rewards


def combine_rewards(prompts: List[str], completions: List[str], **kwargs) -> List[float]:
    """
    Main reward function orchestrator used in train.py.
    Aggregates format, clue, rules, correctness, and reasoning length rewards.
    """
    fmt_res = format_reward(prompts, completions, **kwargs)
    clue_res = clue_reward(prompts, completions, **kwargs)
    rule_res = sudoku_rules_reward(prompts, completions, **kwargs)
    corr_res = correctness_reward(prompts, completions, **kwargs)
    think_res = think_length_reward(prompts, completions, **kwargs)
    
    total_rewards = []
    for f, cl, ru, co, th in zip(fmt_res, clue_res, rule_res, corr_res, think_res):
        total_rewards.append(f + cl + ru + co + th)
        
    return total_rewards
