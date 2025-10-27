## Rec Engine — model

A small recommendation model for pastors/traits. This directory contains code to train a factorization-style model and to generate recommendations from saved artifacts.

### Purpose
 Built during a hackathon, this module serves as the recommendation engine for a prototype app intended to help people who are exploring new churches discover communities that fit them. The engine blends a person's stated preferences and behavior to quickly surface relevant pastors and congregations. The aim is to help people find the right communities faster, reduce church hopping, and give churches a way to onboard the right people.

### Directory structure
- `train_model.py`: trains the model from CSVs under `data/` and writes artifacts under `artifacts/`.
- `query_model.py`: loads saved artifacts and produces top-K recommendations for a sample user payload.
- `classes/`: dataset and model classes used during training/inference.
- `utils/`: helpers for mapping, collation, training loop, and saving/loading artifacts.
- `data/`: input CSVs (`user_ratings.csv`, `pastor_traits_mapped.csv`).
- `artifacts/`: saved checkpoints and encoders (created by training).

### Data inputs
- `data/user_ratings.csv` must include at least: `userId`, `pastorId`, `rating` (numeric 0.5–5.0 range expected by code).
- `data/pastor_traits_mapped.csv` must include pastor rows and a `traits` column containing pipe-separated trait tokens that match/resolve to the trait vocabulary.

### Setup
Run from the repository root. Create a virtual environment and install dependencies from `requirements.txt`:

```bash

pip install -r requirements.txt
```

### Training
Train the model and produce artifacts. Run from the repository root so relative paths to `data/` resolve correctly:

```bash
python train_model.py
```

Outputs (example) under `artifacts/<run_id>/`:
- `checkpoint.pt`: model weights
- `user_encoder.pkl`, `pastor_encoder.pkl`: label encoders
- `pastor_trait_ids.pkl`: mapping from internal pastor index to trait id tensors

Adjustable knobs inside `train_model.py`:
- `EPOCHS`, `SEED`, optimizer config, and loader batch sizes
- device auto-selects CUDA if available

### Inference / querying
`query_model.py` loads artifacts from `artifacts/<run_id>/` and prints top recommendations for a sample payload defined inside the file (`json_from_user`). To run:

```bash
python query_model.py
```

What it does:
- Loads artifacts via `utils.save_or_load.load_artifacts`
- Rebuilds mappings with `utils.model.build_mappings`
- Blends stated trait preferences with swipe behavior
- Ranks unseen candidates and prints top-K with basic explanations

To use your own inputs, edit `json_from_user` in `query_model.py` (trait selections and swipes).

### Troubleshooting
- File not found: ensure you run commands from the repository root so `data/` relative paths resolve.
- Torch CUDA errors: install a CUDA-specific wheel matching your system; set `DEVICE` fallback is handled in code.
- Trait resolution errors: verify trait tokens in `pastor_traits_mapped.csv` match the vocabulary implied by training.

### Notes
- Artifacts are versioned by a run id directory (e.g., `model_1760050628/`). Point `query_model.py` at the desired run by setting `model_path`.
- Random seeds are set for some components but complete determinism is not guaranteed across hardware/backends.

