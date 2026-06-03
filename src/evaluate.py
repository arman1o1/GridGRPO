import argparse
import os
import json
import re
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sudoku_generator import Sudoku4x4
from reward_functions import parse_grid, parse_puzzle_from_prompt

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Sudoku GRPO reasoner model.")
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Base model name on HF."
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        default=None,
        help="Path to the fine-tuned LoRA adapter (if any)."
    )
    parser.add_argument(
        "--test_data",
        type=str,
        default="data/sudoku_val.json",
        help="Path to Sudoku test json dataset."
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=50,
        help="Number of samples to evaluate."
    )
    return parser.parse_args()


def check_sudoku_rules(grid: list) -> bool:
    """Verifies if rows, columns, and 2x2 blocks have unique 1-4 elements."""
    # Rows
    for r in range(4):
        if len(set(grid[r])) != 4 or any(x < 1 or x > 4 for x in grid[r]):
            return False
            
    # Columns
    for c in range(4):
        col = [grid[r][c] for r in range(4)]
        if len(set(col)) != 4:
            return False
            
    # Boxes
    boxes = [(0, 0), (0, 2), (2, 0), (2, 2)]
    for start_r, start_c in boxes:
        box = []
        for r in range(start_r, start_r + 2):
            for c in range(start_c, start_c + 2):
                box.append(grid[r][c])
        if len(set(box)) != 4:
            return False
            
    return True


def check_clues_match(grid: list, puzzle: list) -> bool:
    """Verifies that non-zero clues from the original puzzle match the solved grid."""
    for r in range(4):
        for c in range(4):
            if puzzle[r][c] != 0 and grid[r][c] != puzzle[r][c]:
                return False
    return True


def detect_backtracking(think_block: str) -> bool:
    """
    Heuristic to check if reasoning markers like backtracking, correction,
    or rethinking occurred inside the thinking block.
    """
    patterns = [
        r"\b(wait|no|instead|error|mistake|incorrect)\b",
        r"\b(backtrack|re-evaluate|re-examine|let's retry|correction)\b",
        r"let's check",
        r"doesn't work"
    ]
    for pattern in patterns:
        if re.search(pattern, think_block.lower()):
            return True
    return False


def main():
    args = parse_args()
    
    # Load dataset
    if not os.path.exists(args.test_data):
        print(f"Test data file {args.test_data} not found. Please run the generator first.")
        return
        
    with open(args.test_data, "r") as f:
        test_data = json.load(f)
        
    samples = test_data[:args.num_samples]
    print(f"Loaded {len(samples)} test cases.")

    # Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Load Model
    print("Loading model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        device_map="auto" if device == "cuda" else None
    )
    
    if args.adapter_path:
        print(f"Loading LoRA adapter from: {args.adapter_path}...")
        model = PeftModel.from_pretrained(model, args.adapter_path)
        
    model.eval()
    if device == "cpu":
        model = model.to("cpu")
        
    print(f"Device: {device}")
    
    # Track stats
    format_successes = 0
    clues_matched = 0
    rules_satisfied = 0
    fully_correct = 0
    total_samples = len(samples)
    
    backtracking_detected_count = 0
    total_think_len = 0
    think_blocks_found = 0
    
    print("\nStarting evaluation...")
    for idx, sample in enumerate(tqdm(samples)):
        puzzle = sample["puzzle"]
        prompt = sample["prompt"]
        
        inputs = tokenizer(prompt, return_tensors="pt")
        if device == "cuda":
            inputs = {k: v.cuda() for k, v in inputs.items()}
            
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=384,
                do_sample=False,  # Greedy decoding for evaluation
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
            
        # Decode the output (excluding prompt)
        prompt_len = inputs["input_ids"].shape[1]
        completion = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)
        
        # Parse think block
        think_match = re.search(r'<think>(.*?)</think>', completion, re.DOTALL)
        think_content = think_match.group(1).strip() if think_match else ""
        
        if think_content:
            think_blocks_found += 1
            total_think_len += len(think_content)
            if detect_backtracking(think_content):
                backtracking_detected_count += 1
                
        # Parse grid
        parsed = parse_grid(completion)
        
        is_format_ok = parsed is not None
        is_clues_ok = is_format_ok and check_clues_match(parsed, puzzle)
        is_rules_ok = is_format_ok and check_sudoku_rules(parsed)
        is_correct = is_clues_ok and is_rules_ok
        
        if is_format_ok:
            format_successes += 1
        if is_clues_ok:
            clues_matched += 1
        if is_rules_ok:
            rules_satisfied += 1
        if is_correct:
            fully_correct += 1
            
        # Print sample failures/successes for inspection (first 3)
        if idx < 3:
            print(f"\n--- Sample {idx + 1} ---")
            print("Prompt Puzzle:")
            print(Sudoku4x4.print_board(puzzle))
            print("\nModel Output completion:")
            print(completion)
            print("-" * 40)
            print(f"Format Valid: {is_format_ok} | Clues Match: {is_clues_ok} | Rules Met: {is_rules_ok} | Perfect: {is_correct}")
            if think_content:
                print(f"Think Length: {len(think_content)} chars")
                print(f"Backtracking detected: {detect_backtracking(think_content)}")
            print("=" * 60)

    # Print Final Summary Table
    print("\n" + "=" * 50)
    print("📊 EVALUATION RESULTS SUMMARY")
    print("=" * 50)
    print(f"Total Evaluated Samples: {total_samples}")
    print(f"Format Success Rate:     {format_successes / total_samples:.2%} ({format_successes}/{total_samples})")
    print(f"Clues Match Rate:        {clues_matched / total_samples:.2%} ({clues_matched}/{total_samples})")
    print(f"Rules Satisfaction Rate: {rules_satisfied / total_samples:.2%} ({rules_satisfied}/{total_samples})")
    print(f"Fully Correct Solved:    {fully_correct / total_samples:.2%} ({fully_correct}/{total_samples})")
    print("-" * 50)
    print(f"Think Blocks Found:      {think_blocks_found}/{total_samples}")
    if think_blocks_found > 0:
        print(f"Avg Think Length:        {total_think_len / think_blocks_found:.1f} chars")
        print(f"Backtracking Rate:       {backtracking_detected_count / think_blocks_found:.2%} ({backtracking_detected_count}/{think_blocks_found})")
    print("=" * 50)

if __name__ == "__main__":
    main()
