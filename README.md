# ComeTrainMyAI

A human-in-the-loop image classification service. A FastAPI app serves
predictions from a live ViT model and a shadow candidate model side by side,
collects user corrections as feedback, and tracks model versions through a
central registry backed by S3.

## Architecture

- **`inference/main.py`** — FastAPI app. `POST /predict` runs an uploaded
  image through both the `LIVE` and `SHADOW` models and stores the result;
  the `/feedback` endpoints let a user attach a corrected label to a past
  prediction.
- **`inference/registry.py`** — SQLite-backed model registry: tracks every
  model version's status (`LIVE` / `SHADOW` / `ARCHIVED` / `FAILED`) and
  metrics, enforces a single `LIVE` model at a time, and writes an
  `activity_log` audit trail for every mutation.
- **`inference/storage.py`** — S3 helpers for uploading/downloading model
  and dataset artifacts (`boto3`, lazily-created client).
- **`inference/model_loader.py`** — loads the current `LIVE`/`SHADOW` model
  bundles by querying the registry, downloading from S3 into a local cache
  (`inference/data/models/<version>/`) only on a cache miss.
- **`inference/db.py`** — SQLite storage for predictions and feedback.
- **`scripts/seed_registry.py`** — one-time, idempotent bootstrap: downloads
  the default HuggingFace models, uploads them to S3, and registers them as
  `v1` (`LIVE`) / `v2` (`SHADOW`).

All service data (SQLite DB, cached model weights, stored prediction images)
lives under `inference/data/`, which is gitignored.

## Setup

```bash
python -m venv venv
venv/Scripts/activate          # or `source venv/bin/activate` on Unix
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in:

- `S3_BUCKET_NAME` — an S3 bucket you can read/write (required for any
  registry/storage operation)
- `AWS_REGION` — defaults to `us-east-1`
- AWS credentials, unless you're relying on `~/.aws/credentials` or an IAM role
- `LIVE_MODEL` / `SHADOW_MODEL` — HuggingFace model IDs used only by the
  seeder script (defaults: `google/vit-base-patch16-224` /
  `google/vit-base-patch16-384`)

## Running

The registry must be seeded before the API can start — there is no
HuggingFace fallback at boot:

```bash
python -m scripts.seed_registry
uvicorn inference.main:app --reload
```

Re-running the seeder is a no-op once a `LIVE` model is registered.

## API

| Method | Path                    | Purpose                                   |
|--------|-------------------------|--------------------------------------------|
| POST   | `/predict`               | Classify an uploaded image (live + shadow) |
| GET    | `/feedback`              | List predictions, optionally filtered by `has_feedback` |
| GET    | `/feedback/{id}`         | Get feedback for one prediction            |
| POST   | `/feedback/{id}`         | Submit a corrected label                   |
| POST   | `/feedback/batch`        | Submit corrections for multiple predictions |
| DELETE | `/feedback/{id}`         | Delete a prediction and its stored image   |

Interactive docs at `/docs` once the server is running.

## Testing

```bash
pip install -r requirements-dev.txt
python -m behave
```

The suite mocks model loading/inference and S3 access, so it runs without
real AWS credentials or network access. See
`docs/model-registry-verification.md` for a manual, end-to-end verification
walkthrough (including real S3 upload/download).

## Project status

This is Phase 2 of a larger plan to close the loop from user feedback to
retrained models:

| Phase | Scope                | Status        |
|-------|-----------------------|---------------|
| 2.1   | Model Registry         | Done          |
| 2.2   | Feedback Storage       | Not started   |
| 2.3   | Dataset Builder        | Not started   |
| 2.4   | Retraining Pipeline    | Not started   |
| 2.5   | Evaluation Pipeline    | Not started   |
| 2.6–2.8 | Promotion gate, shadow traffic eval, weekly automation | Deferred until 2.1–2.5 are trustworthy |

Design docs for the model registry live in
`docs/model-registry-verification.md` (manual verification guide) and
`docs/superpowers/` (implementation plan/spec).
