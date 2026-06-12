# Model Registry & S3-Backed Model Loading - Manual Verification

This guide walks through manually verifying the two layers that together
replace the old "load LIVE/SHADOW models from HuggingFace on every boot"
behavior:

- **Model registry + S3 storage** (`inference/registry.py`,
  `inference/storage.py`) - the source of truth for which model versions
  exist, their status (`LIVE`/`SHADOW`/`ARCHIVED`/`FAILED`), and where their
  artifacts live in S3.
- **Registry/S3-backed model loading** (`inference/model_loader.py`,
  `scripts/seed_registry.py`, wired into `inference/main.py`) - bootstraps
  the registry from HuggingFace once, then on every boot loads the current
  `LIVE` and `SHADOW` model bundles from the registry, downloading from S3
  into a local cache only if they aren't already present.

`inference/main.py` depends on both layers (it calls
`model_loader.load_live_bundle()` / `load_shadow_bundle()`, which in turn
call `registry.get_live_model()` / `get_latest_shadow_model()` and
`storage.download_directory()`). The steps below verify each layer on its
own and the two working together end to end.

## Automated tests

The behave suite covers both layers and can be run as a whole or as
independent subsets:

```bash
# Everything
python -m behave

# Registry + S3 storage only
python -m behave features/registry.feature features/storage.feature

# Model loader + seeder only
python -m behave features/model_loader.feature features/seed_registry.feature
```

All three should report 0 failures. The subsets above don't depend on each
other or on real AWS - `features/environment.py` mocks the model
processor/model classes and patches `storage.download_directory` while
importing `inference.main`.

## Prerequisites for manual verification

1. Copy `.env.example` to `.env` and fill in:
   - `S3_BUCKET_NAME` - an S3 bucket you can read/write
   - `AWS_REGION` - region for that bucket
   - AWS credentials (env vars, `~/.aws/credentials`, or an IAM role)
   - `LIVE_MODEL` / `SHADOW_MODEL` (defaults are fine: the two ViT models)
2. `pip install -r requirements.txt`
3. Start from a clean slate: delete `inference/data/predictions.db` and
   `inference/data/models/` if they exist from a previous run.

## 1. Fail-fast with an empty registry

Before seeding, importing `inference.main` should refuse to start:

```bash
python -c "from inference import main"
```

Expected: `RuntimeError: No LIVE model registered. Run scripts/seed_registry.py to bootstrap the registry.`

This confirms `model_loader.load_live_bundle()` is correctly reading
`registry.get_live_model()` and failing fast when the `models` table is
empty.

## 2. Seed the registry

```bash
python -m scripts.seed_registry
```

Expected console output (two lines):

```
Registered v1 (LIVE) from google/vit-base-patch16-224 -> s3://<bucket>/models/model_v1/
Registered v2 (SHADOW) from google/vit-base-patch16-384 -> s3://<bucket>/models/model_v2/
```

This downloads both models from HuggingFace into
`inference/data/models/v1/` and `inference/data/models/v2/`, uploads each
directory to S3 via `storage.upload_directory()`, and registers `v1` as
`LIVE` / `v2` as `SHADOW` via `registry.register_model()`.

## 3. Inspect the registry database

```bash
sqlite3 inference/data/predictions.db
```

```sql
SELECT id, version, status, storage_path, created_at FROM models;
SELECT event_type, model_id, details, created_at FROM activity_log ORDER BY id DESC LIMIT 10;
```

Expected:
- `models` has exactly two rows: `v1` / `LIVE` and `v2` / `SHADOW`, each
  with a `storage_path` of the form `s3://<bucket>/models/model_v{1,2}/`.
- `activity_log` has a `MODEL_REGISTERED` entry for each model, with
  `details` containing the `version` and `status`.

## 4. Verify the S3 artifacts

```bash
aws s3 ls "s3://$S3_BUCKET_NAME/models/model_v1/" --recursive
aws s3 ls "s3://$S3_BUCKET_NAME/models/model_v2/" --recursive
```

Expected: each prefix contains the processor/model files saved by
`AutoImageProcessor.save_pretrained()` / `AutoModelForImageClassification.save_pretrained()`
(`config.json`, `preprocessor_config.json`, model weights, etc.).

## 5. Re-run the seeder - confirm idempotency

```bash
python -m scripts.seed_registry
```

Expected: `A LIVE model is already registered; nothing to do.` - no new S3
uploads and no new rows in `models` or `activity_log`.

## 6. Start the inference service

```bash
uvicorn inference.main:app --reload
```

Expected: clean startup, no `RuntimeError`. `LIVE` and `SHADOW` are loaded
from the registry (`v1`/`v2`). Since step 2 already populated
`inference/data/models/v1/` and `v2/`, `_ensure_local_copy()` finds
`config.json` already present and does **not** re-download from S3.

## 7. Verify S3 download when the local cache is empty

This exercises the "cache miss" path of `_ensure_local_copy()`:

1. Stop the server (Ctrl+C).
2. Delete the local cache only: `rm -rf inference/data/models/v1 inference/data/models/v2`
   (the registry rows and S3 objects from step 2 remain).
3. Restart `uvicorn inference.main:app --reload`.

Expected: `inference/data/models/v1/` and `v2/` are repopulated (via
`storage.download_directory()` from the `storage_path` recorded in the
registry), and the server starts cleanly with no calls to HuggingFace.

## 8. Exercise `/predict` end to end

```bash
curl -X POST http://127.0.0.1:8000/predict -F "file=@/path/to/some/image.jpg"
```

Expected JSON shape:

```json
{
  "id": 1,
  "live":   {"class": "...", "confidence": 0.NN, "model": "v1"},
  "shadow": {"class": "...", "confidence": 0.NN, "model": "v2"}
}
```

The `model` fields should be the registry **versions** (`v1`/`v2`), not the
HuggingFace model identifiers - this confirms `run_inference()` is using
`bundle.name`, which `model_loader` sets to `record["version"]`.

## 9. Confirm the prediction was persisted

```bash
sqlite3 inference/data/predictions.db \
  "SELECT id, live_model, shadow_model FROM predictions ORDER BY id DESC LIMIT 1;"
```

Expected: `live_model = v1`, `shadow_model = v2`, matching the `/predict`
response from step 8.

## Resetting for a repeat run

To start over from a clean slate (e.g. to re-test seeding):

```bash
rm -rf inference/data/predictions.db inference/data/models inference/data/images
```

Re-running `python -m scripts.seed_registry` will recreate the registry
tables, re-download/re-upload both models, and register `v1`/`v2` again.
