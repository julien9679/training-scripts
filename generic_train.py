#!/usr/bin/env python3
"""
Generic training script for LLM fine-tuning.
Accepts parameters via CLI args.
Loads dataset from disk, loads model from disk, trains, saves adapter.
"""
import argparse
import torch
from datasets import load_from_disk
from unsloth import FastModel
from trl import SFTTrainer, SFTConfig
from transformers import DataCollatorForLanguageModeling

def main():
    parser = argparse.ArgumentParser(description="Training script for LLM fine-tuning")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory (model + dataset path)")
    parser.add_argument("--dataset-path", type=str, help="Path to tokenized dataset (default: {output_dir}-dataset)")
    parser.add_argument("--block-size", type=int, default=1024, help="Block size / max seq length")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=1, help="Per device train batch size")
    parser.add_argument("--grad-accumulation", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha")
    args = parser.parse_args()

    OUTPUT_DIR = args.output_dir
    DATASET_PATH = args.dataset_path or f"{OUTPUT_DIR}-dataset"
    BLOCK_SIZE = args.block_size
    NUM_EPOCHS = args.epochs
    LEARNING_RATE = args.lr
    BATCH_SIZE = args.batch_size
    GRAD_ACCUMULATION = args.grad_accumulation
    LORA_R = args.lora_r
    LORA_ALPHA = args.lora_alpha

    # 1. Load tokenized dataset from disk
    print(f"Loading dataset from {DATASET_PATH}...")
    dataset = load_from_disk(DATASET_PATH)
    print(f"Dataset size: {len(dataset)} examples")

    # 2. Load model + LoRA from disk
    print(f"Loading model from {OUTPUT_DIR}...")
    model, tokenizer = FastModel.from_pretrained(
        model_name=OUTPUT_DIR,
        max_seq_length=BLOCK_SIZE,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
        dtype=None,
        device_map="auto",
    )

    # 3. Setup training config
    print("Setting up training...")
    training_config = SFTConfig(
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUMULATION,
        warmup_steps=50,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=10,
        save_steps=200,
        save_total_limit=2,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        max_grad_norm=0.3,
        seed=3407,
        output_dir=OUTPUT_DIR,
        report_to="none",
        remove_unused_columns=False,
        dataset_text_field=None,
        max_seq_length=BLOCK_SIZE,
    )

    # 4. Setup trainer
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    print("Initializing SFTrainer...")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        data_collator=data_collator,
        max_seq_length=BLOCK_SIZE,
        args=training_config,
    )

    # 5. Train and save
    print("Starting training...")
    torch.cuda.empty_cache()
    trainer_stats = trainer.train()

    print(f"\nSaving LoRA adapter to {OUTPUT_DIR}...")
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("\nTraining complete!")
    print(f"LoRA adapter saved to: {OUTPUT_DIR}")

    m = trainer_stats.metrics
    print(f"Train loss        : {m.get('train_loss', 'N/A')}")
    print(f"Train runtime (s) : {m.get('train_runtime', 'N/A')}")

if __name__ == "__main__":
    main()
