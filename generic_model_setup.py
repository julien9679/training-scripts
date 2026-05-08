#!/usr/bin/env python3
"""
Generic model setup script.
Loads base model, applies LoRA, saves to {output_dir}/
Accepts parameters via CLI args.
"""
import argparse
import os
import torch
from unsloth import FastModel

def main():
    parser = argparse.ArgumentParser(description="Model setup for LLM training")
    parser.add_argument("--base-model", type=str, required=True, help="Base model name (e.g., google/gemma-3-4b-it)")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory name")
    parser.add_argument("--block-size", type=int, default=1024, help="Block size / max seq length")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load model in 4-bit quantization")
    parser.add_argument("--lora-dropout", type=float, default=0.0, help="LoRA dropout")
    args = parser.parse_args()

    BASE_MODEL = args.base_model
    OUTPUT_DIR = args.output_dir
    BLOCK_SIZE = args.block_size
    LORA_R = args.lora_r
    LORA_ALPHA = args.lora_alpha
    LOAD_IN_4BIT = args.load_in_4bit

    print(f"Loading {BASE_MODEL}...")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:32"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.empty_cache()

    model, tokenizer = FastModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=BLOCK_SIZE,
        load_in_4bit=LOAD_IN_4BIT,
        use_gradient_checkpointing="unsloth",
        dtype=None,
        device_map="auto",
    )

    print("Applying LoRA adapters...")
    model = FastModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=args.lora_dropout,
        use_dora=False,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        random_state=3407,
    )

    model.print_trainable_parameters()

    print(f"Saving model to {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Done! Run train script next.")

if __name__ == "__main__":
    main()
