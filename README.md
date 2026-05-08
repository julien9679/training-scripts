# Training Scripts

Generic training scripts for the Occitan LLM Box training pipeline.
Called by the FastAPI service (`training_api`).

## Scripts

- `generic_dataset_prep.py` — Dataset preparation (step=dataset)
- `generic_model_setup.py` — LoRA model setup (step=model)
- `generic_train.py` — Training execution (step=train)

## Requirements

Tested with Python 3.11. Install with:

```bash
pip install -r requirements.txt
```

## Usage

These scripts are invoked by the FastAPI service with auto-generated CLI arguments.
