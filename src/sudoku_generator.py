import random
import json
import os
from typing import List, Tuple, Optional

class Sudoku4x4:
    """
    Utility class for 4x4 Sudoku puzzles.
    Cells are 0 (empty) or 1-4.
    Subgrids are 2x2.
    """
    
    @staticmethod
    def print_board(board: List[List[int]]) -> str:
        """Formats the board as a neat string representation."""
        lines = []
        for i, row in enumerate(board):
            if i > 0 and i % 2 == 0:
                lines.append("-" * 11)
            row_str = []
            for j, val in enumerate(row):
                if j > 0 and j % 2 == 0:
                    row_str.append("|")
                row_str.append(str(val) if val != 0 else ".")
            lines.append(" ".join(row_str))
        return "\n".join(lines)

    @staticmethod
    def is_valid(board: List[List[int]], row: int, col: int, num: int) -> bool:
        """Checks if placing 'num' at board[row][col] is valid."""
        # Row check
        for c in range(4):
            if board[row][c] == num:
                return False
        
        # Column check
        for r in range(4):
            if board[r][col] == num:
                return False
        
        # 2x2 Box check
        start_row, start_col = 2 * (row // 2), 2 * (col // 2)
        for r in range(start_row, start_row + 2):
            for c in range(start_col, start_col + 2):
                if board[r][c] == num:
                    return False
                    
        return True

    @staticmethod
    def solve(board: List[List[int]]) -> bool:
        """Solves the Sudoku board in-place using backtracking. Returns True if solved."""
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
    def count_solutions(board: List[List[int]], limit: int = 2) -> int:
        """Counts solutions to verify uniqueness. Stop counting if we exceed limit."""
        solutions_count = 0
        
        def backtrack(b: List[List[int]]) -> bool:
            nonlocal solutions_count
            if solutions_count >= limit:
                return True
                
            for r in range(4):
                for c in range(4):
                    if b[r][c] == 0:
                        for num in range(1, 5):
                            if Sudoku4x4.is_valid(b, r, c, num):
                                b[r][c] = num
                                backtrack(b)
                                b[r][c] = 0
                        return False
            solutions_count += 1
            return False

        # Make copy of board to avoid side effects
        board_copy = [row[:] for row in board]
        backtrack(board_copy)
        return solutions_count

    @staticmethod
    def generate_completed_board() -> List[List[int]]:
        """Generates a random completed, valid 4x4 Sudoku board."""
        board = [[0] * 4 for _ in range(4)]
        
        def fill_board(b: List[List[int]]) -> bool:
            for r in range(4):
                for c in range(4):
                    if b[r][c] == 0:
                        numbers = list(range(1, 5))
                        random.shuffle(numbers)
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
    def generate_puzzle(completed_board: List[List[int]], num_masked: int) -> List[List[int]]:
        """Masks random cells while ensuring the puzzle has a unique solution."""
        attempts = 0
        max_attempts = 100
        
        while attempts < max_attempts:
            puzzle = [row[:] for row in completed_board]
            # List of all coordinates
            coords = [(r, c) for r in range(4) for c in range(4)]
            random.shuffle(coords)
            
            # Mask cells
            masked = 0
            for r, c in coords:
                if masked >= num_masked:
                    break
                temp = puzzle[r][c]
                puzzle[r][c] = 0
                
                # Check uniqueness
                if Sudoku4x4.count_solutions(puzzle) == 1:
                    masked += 1
                else:
                    puzzle[r][c] = temp  # backtrack mask
            
            if masked == num_masked:
                return puzzle
                
            attempts += 1
            
        # Fallback: if we couldn't get target mask, return whatever we have that's valid
        return puzzle


def create_sudoku_prompt(puzzle: List[List[int]]) -> str:
    """Formats the prompt for the LLM solver."""
    puzzle_str = json.dumps(puzzle)
    return (
        f"Solve this 4x4 Sudoku puzzle. Empty cells are represented by 0.\n\n"
        f"Input Puzzle:\n{puzzle_str}\n\n"
        f"You must think step-by-step inside <think>...</think> tags, analyzing rows, columns, and 2x2 boxes.\n"
        f"Then, output the final fully completed grid inside <grid>...</grid> tags as a nested JSON list format (e.g. [[1,2,3,4],[3,4,1,2],[4,1,2,3],[2,3,4,1]])."
    )


def generate_dataset(num_samples: int, min_masked: int = 4, max_masked: int = 7) -> List[dict]:
    """Generates a dataset of puzzles and metadata."""
    dataset = []
    for _ in range(num_samples):
        completed = Sudoku4x4.generate_completed_board()
        num_masked = random.randint(min_masked, max_masked)
        puzzle = Sudoku4x4.generate_puzzle(completed, num_masked)
        
        prompt = create_sudoku_prompt(puzzle)
        target = f"<grid>{json.dumps(completed)}</grid>"
        
        dataset.append({
            "puzzle": puzzle,
            "solution": completed,
            "prompt": prompt,
            "target": target,
            "num_clues": 16 - num_masked
        })
    return dataset


if __name__ == "__main__":
    # Generate default train and val sets
    random.seed(42)
    os.makedirs("data", exist_ok=True)
    
    print("Generating train and validation datasets...")
    train_data = generate_dataset(1000, min_masked=4, max_masked=7)
    val_data = generate_dataset(200, min_masked=4, max_masked=7)
    
    with open("data/sudoku_train.json", "w") as f:
        json.dump(train_data, f, indent=2)
        
    with open("data/sudoku_val.json", "w") as f:
        json.dump(val_data, f, indent=2)
        
    print(f"Generated {len(train_data)} train samples and {len(val_data)} val samples successfully!")
    
    # Sample display
    sample = train_data[0]
    print("\n--- Sample Puzzle ---")
    print("Clues Grid:")
    print(Sudoku4x4.print_board(sample["puzzle"]))
    print("\nSolution Grid:")
    print(Sudoku4x4.print_board(sample["solution"]))
    print("\nPrompt:")
    print(sample["prompt"][:200] + "...")
