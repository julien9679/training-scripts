#!/usr/bin/env python3
"""
Generic model setup script.
Loads base model, applies LoRA (or DoRA), saves to {output_dir}/.
Run once per model/rank combination; the result is the checkpoint
that generic_train.py loads for training.
"""
import argparse
import os
import torch
from unsloth import FastModel


def main():
    parser = argparse.ArgumentParser(description="Model setup for LLM training")
    parser.add_argument("--base-model",    type=str,   required=True,
                        help="Base model name or local path (e.g. google/gemma-3-4b-it)")
    parser.add_argument("--output-dir",    type=str,   required=True,
                        help="Directory to save the initialised adapter")
    parser.add_argument("--block-size",    type=int,   default=1024,
                        help="max_seq_length passed to FastModel")
    parser.add_argument("--lora-r",        type=int,   default=16)
    parser.add_argument("--lora-alpha",    type=int,   default=32)
    parser.add_argument("--lora-dropout",  type=float, default=0.0)
    parser.add_argument("--load-in-4bit", action="store_true",
                        help="Load base model in 4-bit quantisation")
    parser.add_argument("--use-dora",     action="store_true",
                        help="Use DoRA instead of standard LoRA")
    args = parser.parse_args()

    print(f"Loading {args.base_model}...")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:32"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.empty_cache()

    model, tokenizer = FastModel.from_pretrained(
        model_name                 = args.base_model,
        max_seq_length             = args.block_size,
        load_in_4bit               = args.load_in_4bit,
        use_gradient_checkpointing = "unsloth",
        dtype                      = None,
        device_map                 = "auto",
    )

    adapter_type = "DoRA" if args.use_dora else "LoRA"
    print(f"Applying {adapter_type} adapters  r={args.lora_r}  alpha={args.lora_alpha}  dropout={args.lora_dropout}...")

    model = FastModel.get_peft_model(
        model,
        r             = args.lora_r,
        lora_alpha    = args.lora_alpha,
        lora_dropout  = args.lora_dropout,
        use_dora      = args.use_dora,
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias          = "none",
        random_state  = 3407,
    )

    model.print_trainable_parameters()

    print(f"Saving to {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    # Move to CPU before saving to avoid meta-device tensor issue
    model = model.to("cpu")
    torch.cuda.empty_cache()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Done. Run generic_train.py --output-dir {args.output_dir} next.")


if __name__ == "__main__":
    main()

