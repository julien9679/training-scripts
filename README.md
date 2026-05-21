# LLM Training Box - Core Execution Scripts

Core Python execution layer for parameter-efficient fine-tuning (PEFT) pipelines. This repository leverages Unsloth and Hugging Face's TRL ecosystem for memory-optimized model updates and efficient token processing on consumer-grade local hardware.

## Architecture and Features

### Format-Agnostic Dataset Preparation (`generic_dataset_prep.py`)

- Collects raw text formatting organized inside distinct structural category subdirectories, such as `literary`, `journalistic`, `grammar`, and `encyclopedic`.
- Implements balancing parameters using explicit category multiplier weights to control corpus representation.
- Saves balanced tokens natively into structured Hugging Face Dataset disk caches.
- Establishes token metrics dynamically using real-time character-to-token ratio heuristics.

### Low-Rank Graph Optimization (`generic_model_setup.py`)

- Loads base model representations using optimized 4-bit quantization mappings via bitsandbytes.
- Dynamically re-configures target attention layer and MLP linear weights, specifically `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`.
- Provides mutually exclusive adapters supporting traditional LoRA, Weight-Decomposed DoRA, or Rank-Stabilized RS-LoRA.

### Dual-Engine Training Processor (`generic_train.py`)

- **SFT Engine (sft)**: Integrates TRL SFTTrainer configured with full sequence token packing (`packing=True`). Concatenates disparate structural inputs across context limits to ensure 100% GPU processing saturation without sequence truncation. Supports NEFTune uniform embedding noise injections.
- **Base Engine (base)**: Formats raw sequences utilizing an inline sequence chunking pipeline (`tokenise_and_chunk`). Bypasses high-level trainer abstractions to deliver clean, explicit comparison baselines.

## Technical Dependencies

The runtime requires a CUDA-capable execution host with standard deep learning utilities configured.

Required packages: `torch`, `unsloth`, `transformers`, `datasets`, `trl`, `bitsandbytes`, `accelerate`.

Install the execution dependencies locally using the command:

```bash
pip install -r requirements.txt
```

## Execution Interface Examples

### Step 1: Initialize Balanced Datasets

```bash
python3 generic_dataset_prep.py \
    --model-name "google/gemma-3-4b-it" \
    --output-dir "./workspace/gemma-4b" \
    --block-size 1024 \
    --literary-mult 2 \
    --grammar-mult 5
```

### Step 2: Configure Graph Adapters

```bash
python3 generic_model_setup.py \
    --base-model "google/gemma-3-4b-it" \
    --output-dir "./workspace/gemma-4b" \
    --block-size 1024 \
    --lora-r 16 \
    --lora-alpha 32 \
    --use-rslora \
    --load-in-4bit
```

### Step 3: Run Model Optimization Loop

```bash
python3 generic_train.py \
    --output-dir "./workspace/gemma-4b" \
    --trainer "sft" \
    --epochs 3 \
    --lr 2e-4 \
    --batch-size 1 \
    --grad-accumulation 8 \
    --neftune-alpha 5.0
```
