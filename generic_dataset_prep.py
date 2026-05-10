#!/usr/bin/env python3
"""
Generic dataset preparation script.
Produces a {"text": content} dataset with category multipliers applied.
Tokenisation and packing are handled by SFTTrainer at training time (packing=True).
For raw Trainer mode, tokenise_and_chunk() in generic_train.py handles this inline.
"""
import argparse
import glob
import random
import os
from datasets import Dataset


def main():
    parser = argparse.ArgumentParser(description="Dataset preparation for LLM training")
    parser.add_argument("--model-name", type=str, required=True,
                        help="Model name (kept for API compatibility; no longer used for tokenisation)")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory name (dataset saved to {output-dir}-dataset/)")
    parser.add_argument("--block-size", type=int, default=1024,
                        help="Block size in tokens (informational only; used for token-count estimate)")
    parser.add_argument("--data-dir", type=str, default="./data",
                        help="Directory containing text files organised in category subdirs")
    parser.add_argument("--literary-mult",     type=int, default=1)
    parser.add_argument("--journalistic-mult", type=int, default=1)
    parser.add_argument("--grammar-mult",      type=int, default=1)
    parser.add_argument("--encyclopedic-mult", type=int, default=1)
    args = parser.parse_args()

    DATA_DIR  = args.data_dir
    MODEL_NAME = args.output_dir

    print("Collecting texts...")
    categories = [
        ("literary",     args.literary_mult),
        ("journalistic", args.journalistic_mult),
        ("grammar",      args.grammar_mult),
        ("encyclopedic", args.encyclopedic_mult),
    ]

    file_counts = {}
    for cat, _ in categories:
        file_counts[cat] = sorted(glob.glob(f"{DATA_DIR}/{cat}/*.txt"))

    if not any(file_counts.values()):
        raise RuntimeError(f"No training text files found under {DATA_DIR}/")

    for cat, mult in categories:
        print(f"  {cat:<16} {len(file_counts[cat])} files  x{mult}")

    texts = []
    for cat, mult in categories:
        for path in file_counts[cat]:
            with open(path, encoding="utf-8") as f:
                content = f.read().strip()
            if content:
                texts.extend([content] * mult)

    random.shuffle(texts)
    print(f"\nTotal text samples after balancing: {len(texts)}")

    # Rough token estimate: Occitan Latin script averages ~4 chars/token
    total_chars = sum(len(t) for t in texts)
    est_tokens  = total_chars // 4
    est_blocks  = est_tokens  // args.block_size
    print(f"Estimated tokens : ~{est_tokens:,}")
    print(f"Estimated blocks : ~{est_blocks:,} (block_size={args.block_size})")

    dataset = Dataset.from_dict({"text": texts})

    output_path = f"{MODEL_NAME}-dataset"
    os.makedirs(output_path, exist_ok=True)
    dataset.save_to_disk(output_path)
    print(f"\nSaved dataset to {output_path}/")
    print(f"Dataset examples : {len(dataset)}")


if __name__ == "__main__":
    main()

