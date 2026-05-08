#!/usr/bin/env python3
"""
Generic dataset preparation script.
Accepts model parameters via CLI args.
Saves tokenized dataset to {output_dir}-dataset/
"""
import argparse
import glob
import random
import os
from datasets import Dataset

def main():
    parser = argparse.ArgumentParser(description="Dataset preparation for LLM training")
    parser.add_argument("--model-name", type=str, required=True, help="Model name (e.g., google/gemma-3-4b-it)")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory name")
    parser.add_argument("--block-size", type=int, default=1024, help="Block size for chunking")
    parser.add_argument("--data-dir", type=str, default="./data", help="Directory containing text files")
    parser.add_argument("--literary-mult", type=int, default=1, help="Multiplier for literary texts")
    parser.add_argument("--journalistic-mult", type=int, default=1, help="Multiplier for journalistic texts")
    parser.add_argument("--grammar-mult", type=int, default=1, help="Multiplier for grammar texts")
    parser.add_argument("--encyclopedic-mult", type=int, default=1, help="Multiplier for encyclopedic texts")
    args = parser.parse_args()

    DATA_DIR = args.data_dir
    BLOCK_SIZE = args.block_size
    MODEL_NAME = args.output_dir

    print("Collecting texts...")
    literary_files = sorted(glob.glob(f"{DATA_DIR}/literary/*.txt"))
    journalistic_files = sorted(glob.glob(f"{DATA_DIR}/journalistic/*.txt"))
    grammar_files = sorted(glob.glob(f"{DATA_DIR}/grammar/*.txt"))
    encyclopedic_files = sorted(glob.glob(f"{DATA_DIR}/encyclopedic/*.txt"))

    if not any([literary_files, journalistic_files, grammar_files, encyclopedic_files]):
        raise RuntimeError(f"No training text files found under {DATA_DIR}/")

    print(f"Literary files:      {len(literary_files)}  x{args.literary_mult}")
    print(f"Journalistic files:  {len(journalistic_files)}  x{args.journalistic_mult}")
    print(f"Grammar files:       {len(grammar_files)}  x{args.grammar_mult}")
    print(f"Encyclopedic files:  {len(encyclopedic_files)}  x{args.encyclopedic_mult}")

    texts = []

    for path in literary_files:
        with open(path, encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            texts.extend([content] * args.literary_mult)

    for path in journalistic_files:
        with open(path, encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            texts.extend([content] * args.journalistic_mult)

    for path in grammar_files:
        with open(path, encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            texts.extend([content] * args.grammar_mult)

    for path in encyclopedic_files:
        with open(path, encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            texts.extend([content] * args.encyclopedic_mult)

    random.shuffle(texts)
    print(f"Total text samples after balancing: {len(texts)}")

    print("Loading tokenizer...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tk = getattr(tokenizer, "tokenizer", tokenizer)
    eos_id = tk.eos_token_id

    print("Tokenizing and chunking...")
    all_ids = []
    for text in texts:
        ids = tk(text, add_special_tokens=False)["input_ids"]
        all_ids.extend(ids)
        all_ids.append(eos_id)

    total_blocks = len(all_ids) // BLOCK_SIZE
    all_ids = all_ids[: total_blocks * BLOCK_SIZE]

    chunks = [all_ids[i : i + BLOCK_SIZE] for i in range(0, len(all_ids), BLOCK_SIZE)]

    print(f"Total tokens: {total_blocks * BLOCK_SIZE:,}")
    print(f"Total chunks: {len(chunks)}")

    dataset = Dataset.from_dict({
        "input_ids": chunks,
        "attention_mask": [[1] * BLOCK_SIZE for _ in chunks],
        "labels": chunks,
    })

    # Save to disk
    output_path = f"{MODEL_NAME}-dataset"
    os.makedirs(output_path, exist_ok=True)
    dataset.save_to_disk(output_path)
    print(f"Saved tokenized dataset to {output_path}/")
    print(f"Dataset size: {len(dataset)} examples")

if __name__ == "__main__":
    main()
