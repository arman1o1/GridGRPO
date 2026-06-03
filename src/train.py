import argparse
import os
import json
import random
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType
from trl import GRPOConfig, GRPOTrainer
from sudoku_generator import generate_dataset
from reward_functions import (
    format_reward,
    clue_reward,
    sudoku_rules_reward,
    correctness_reward,
    think_length_reward
)

def parse_args():
    parser = argparse.ArgumentParser(description="GRPO fine-tuning for 4x4 Sudoku logic puzzles.")
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Base model to fine-tune from HF hub."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./results/sudoku_grpo",
        help="Directory to save the fine-tuned model and check points."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs."
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-6,
        help="Learning rate."
    )
    parser.add_argument(
        "--group_size",
        type=int,
        default=8,
        help="Number of generations per prompt in GRPO."
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Per-device train batch size."
    )
    parser.add_argument(
        "--accumulation_steps",
        type=int,
        default=8,
        help="Gradient accumulation steps."
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Load the model in 4-bit precision using bitsandbytes."
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run a single training step to verify compilation and paths."
    )
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Ensure datasets exist, generate if missing
    os.makedirs("data", exist_ok=True)
    train_path = "data/sudoku_train.json"
    val_path = "data/sudoku_val.json"
    
    if not os.path.exists(train_path) or not os.path.exists(val_path):
        print("Data files not found. Auto-generating datasets...")
        random.seed(42)
        train_data = generate_dataset(1000, min_masked=4, max_masked=7)
        val_data = generate_dataset(200, min_masked=4, max_masked=7)
        
        with open(train_path, "w") as f:
            json.dump(train_data, f, indent=2)
        with open(val_path, "w") as f:
            json.dump(val_data, f, indent=2)
        print(f"Generated datasets: {len(train_data)} train samples, {len(val_data)} val samples.")
    else:
        with open(train_path, "r") as f:
            train_data = json.load(f)
        with open(val_path, "r") as f:
            val_data = json.load(f)
        print(f"Loaded datasets: {len(train_data)} train samples, {len(val_data)} val samples.")
        
    # Convert datasets to HuggingFace Dataset
    train_dataset = Dataset.from_list([{"prompt": x["prompt"]} for x in train_data])
    val_dataset = Dataset.from_list([{"prompt": x["prompt"]} for x in val_data])
    
    # If dry-run, subset datasets to tiny size
    if args.dry_run:
        train_dataset = train_dataset.select(range(2))
        val_dataset = val_dataset.select(range(1))
        args.epochs = 1
        args.output_dir = "./results/sudoku_grpo_dry_run"
        print("Dry run mode: dataset reduced to 2 samples, 1 epoch.")

    # Quantization setup
    device_map = "auto"
    bnb_config = None
    if args.quantize:
        print("Enabling 4-bit quantization...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            bnb_4bit_use_double_quant=True
        )
    
    # Load Tokenizer
    print(f"Loading tokenizer for model: {args.model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Load Model
    print(f"Loading model: {args.model_name}...")
    model_kwargs = {
        "trust_remote_code": True,
        "device_map": device_map,
        "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    }
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config
        
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        **model_kwargs
    )
    
    # Setup PEFT LoRA Config
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    # Enable gradient checkpointing for memory efficiency
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled.")

    # Configure GRPOConfig
    training_args = GRPOConfig(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.1,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accumulation_steps,
        num_generations=args.group_size,
        max_completion_length=384,
        generation_kwargs={
            "temperature": 0.9,
            "top_p": 0.95,
            "do_sample": True,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        },
        logging_steps=1 if args.dry_run else 10,
        eval_steps=1 if args.dry_run else 50,
        save_steps=1 if args.dry_run else 50,
        save_total_limit=2,
        bf16=torch.cuda.is_available(),
        fp16=False,
        remove_unused_columns=False,
        report_to=[],  # Avoid reporting to wandb/tensorboard automatically in dry_run
    )
    
    # Create GRPOTrainer
    print("Initializing GRPOTrainer...")
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[
            format_reward,
            clue_reward,
            sudoku_rules_reward,
            correctness_reward,
            think_length_reward
        ],
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    
    # Start Training
    print("Starting training...")
    trainer.train()
    
    # Save Model Adapter
    print(f"Saving fine-tuned adapter to {args.output_dir}...")
    trainer.save_model(args.output_dir)
    print("Training process completed successfully!")

if __name__ == "__main__":
    main()
