#!/usr/bin/env python3
"""
Generic training script for LLM fine-tuning.

Two trainer modes:
  sft  — SFTTrainer with packing=True (default).
          SFTTrainer tokenises the raw {"text": ...} dataset, concatenates all
          token streams, and chunks into max_seq_length blocks via
          ConstantLengthDataset.  This is the correct use of SFTTrainer for
          long-text domain adaptation: no truncation, no pre-tokenisation needed.
          NEFTune noise is available via --neftune-alpha.

  base — Raw HuggingFace Trainer.
          Tokenises and chunks inline (tokenise_and_chunk()), reproducing the
          old pipeline without the SFTTrainer abstraction layer.  Useful as a
          control / comparison run.

Dataset format expected: {"text": [str, ...]} — produced by generic_dataset_prep.py.
"""
import argparse
import torch
from datasets import load_from_disk, Dataset
from unsloth import FastModel
from trl import SFTTrainer, SFTConfig
from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def tokenise_and_chunk(raw_dataset, tokenizer, block_size: int) -> Dataset:
    """
    Concatenate-then-chunk pipeline for the raw Trainer mode.
    Equivalent to the old generic_dataset_prep.py tokenisation step,
    but run inline so dataset_prep can stay format-agnostic.
    """
    tk    = getattr(tokenizer, "tokenizer", tokenizer)
    eos   = tk.eos_token_id
    all_ids: list[int] = []

    for text in raw_dataset["text"]:
        ids = tk(text, add_special_tokens=False)["input_ids"]
        all_ids.extend(ids)
        all_ids.append(eos)

    total_blocks = len(all_ids) // block_size
    all_ids = all_ids[: total_blocks * block_size]
    chunks  = [all_ids[i : i + block_size] for i in range(0, len(all_ids), block_size)]

    print(f"Tokenised: {total_blocks * block_size:,} tokens → {len(chunks)} blocks of {block_size}")
    return Dataset.from_dict({
        "input_ids":      chunks,
        "attention_mask": [[1] * block_size for _ in chunks],
        "labels":         chunks,
    })


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Training script for LLM fine-tuning")
    parser.add_argument("--output-dir",       type=str,   required=True)
    parser.add_argument("--dataset-path",     type=str,   default=None,
                        help="Path to dataset (default: {output_dir}-dataset)")
    parser.add_argument("--block-size",       type=int,   default=1024)
    parser.add_argument("--epochs",           type=int,   default=5)
    parser.add_argument("--lr",               type=float, default=2e-4)
    parser.add_argument("--batch-size",       type=int,   default=1)
    parser.add_argument("--grad-accumulation",type=int,   default=8)
    parser.add_argument("--lora-r",           type=int,   default=16)
    parser.add_argument("--lora-alpha",       type=int,   default=32)
    parser.add_argument("--trainer",          choices=["sft", "base"], default="sft",
                        help="sft = SFTTrainer+packing (default); base = raw Trainer")
    parser.add_argument("--neftune-alpha",    type=float, default=0.0,
                        help="NEFTune noise alpha (sft mode only; 0 = disabled, typical: 5–15)")
    args = parser.parse_args()

    OUTPUT_DIR   = args.output_dir
    DATASET_PATH = args.dataset_path or f"{OUTPUT_DIR}-dataset"
    BLOCK_SIZE   = args.block_size

    # Shared TrainingArguments kwargs
    common = dict(
        per_device_train_batch_size  = args.batch_size,
        gradient_accumulation_steps  = args.grad_accumulation,
        warmup_steps                 = 50,
        num_train_epochs             = args.epochs,
        learning_rate                = args.lr,
        bf16                         = torch.cuda.is_bf16_supported(),
        fp16                         = not torch.cuda.is_bf16_supported(),
        logging_steps                = 10,
        save_steps                   = 200,
        save_total_limit             = 2,
        optim                        = "paged_adamw_8bit",
        weight_decay                 = 0.01,
        lr_scheduler_type            = "cosine",
        max_grad_norm                = 0.3,
        seed                         = 3407,
        output_dir                   = OUTPUT_DIR,
        report_to                    = "none",
    )

    # Load dataset
    print(f"Loading dataset from {DATASET_PATH}...")
    raw_dataset = load_from_disk(DATASET_PATH)
    print(f"Dataset examples: {len(raw_dataset)}")

    # Load model
    print(f"Loading model from {OUTPUT_DIR}...")
    model, tokenizer = FastModel.from_pretrained(
        model_name              = OUTPUT_DIR,
        max_seq_length          = BLOCK_SIZE,
        load_in_4bit            = True,
        use_gradient_checkpointing = "unsloth",
        dtype                   = None,
        low_cpu_mem_usage       = True,
        offload_state_dict       = True,
        device_map              = "auto",
    )
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # SFT mode  — SFTTrainer + packing
    # ------------------------------------------------------------------
    if args.trainer == "sft":
        neftune = args.neftune_alpha if args.neftune_alpha > 0 else None
        print(f"Trainer : SFTTrainer  packing=True  neftune_alpha={neftune}")

        config = SFTConfig(
            **common,
            max_seq_length       = BLOCK_SIZE,
            dataset_text_field   = "text",
            packing              = True,
            neftune_noise_alpha  = neftune,
        )
        trainer = SFTTrainer(
            model        = model,
            tokenizer    = tokenizer,
            train_dataset = raw_dataset,
            args         = config,
        )

    # ------------------------------------------------------------------
    # Base mode  — raw Trainer + manual tokenise+chunk
    # ------------------------------------------------------------------
    else:
        print("Trainer : raw Trainer  (manual tokenise+chunk)")
        dataset  = tokenise_and_chunk(raw_dataset, tokenizer, BLOCK_SIZE)
        collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

        config = TrainingArguments(
            **common,
            remove_unused_columns = False,
        )
        trainer = Trainer(
            model         = model,
            tokenizer     = tokenizer,
            train_dataset = dataset,
            data_collator = collator,
            args          = config,
        )

    # Train
    print("Starting training...")
    torch.cuda.empty_cache()
    stats = trainer.train()

    # Save adapter
    print(f"\nSaving adapter to {OUTPUT_DIR}...")
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    m = stats.metrics
    print(f"Train loss        : {m.get('train_loss', 'N/A')}")
    print(f"Train runtime (s) : {m.get('train_runtime', 'N/A')}")
    print("Done!")


if __name__ == "__main__":
    main()

