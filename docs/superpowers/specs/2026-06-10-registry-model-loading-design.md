# Registry + S3 Backed Model Loading, with Seeder Script

## Goal

Replace direct HuggingFace model loading in `inference/main.py` with loading
from the model registry + S3 (built in Phase 2.1), and add a seeder script
that bootstraps the registry/S3 with the current default models so the
service has something to load.

## Background

- `inference/registry.py` (Phase 2.1, already implemented) provides a
  `models` table with statuses `LIVE | SHADOW | ARCHIVED | FAILED` and an
  `activity_log` audit trail.
- `inference/storage.py` (Phase 2.1) provides S3 URI helpers
  (`model_s3_uri(version)`, `dataset_s3_uri(version)`) plus
  `upload_directory` / `download_directory` via boto3, configured via
  `S3_BUCKET_NAME` / `AWS_REGION`.
- Currently `inference/main.py` loads `LIVE` and `SHADOW` model bundles
  directly from HuggingFace via the `LIVE_MODEL` / `SHADOW_MODEL` env vars
  (defaults: `google/vit-base-patch16-224` / `google/vit-base-patch16-384`).
  The registry and S3 bucket are not populated by anything yet.

## Decisions

1. The seeder seeds a LIVE+SHADOW pair mirroring current defaults: `v1`
   (from `google/vit-base-patch16-224`) registered as `LIVE`, `v2` (from
   `google/vit-base-patch16-384`) registered as `SHADOW`.
2. If the registry has no LIVE (or no SHADOW) model at startup, the
   inference service fails fast with a clear error pointing at the seeder
   script. There is no HuggingFace fallback - the registry/S3 fully replace
   direct HF loading for the running app.
3. When multiple SHADOW models exist, the inference service loads the most
   recently registered one, via a new `registry.get_latest_shadow_model()`.
4. Downloaded model artifacts are cached at `inference/data/models/<version>/`
   (alongside the existing SQLite db / images, already gitignored). Startup
   skips re-downloading from S3 if `config.json` is already present in that
   directory.

## Architecture & Components

**New module `inference/model_loader.py`**
- `load_live_bundle()` - queries `registry.get_live_model()`, ensures the
  local cache directory `inference/data/models/<version>/` is populated
  (downloading from S3 via `storage.download_directory` if needed), then
  loads via `load_bundle()` against that local path.
- `load_shadow_bundle()` - same, via `registry.get_latest_shadow_model()`.
- Both raise `RuntimeError` with a message pointing at
  `scripts/seed_registry.py` if the registry returns `None`.
- `load_bundle()` (currently in `inference/main.py`) moves here, since it's
  now solely used by these two functions.

**`inference/registry.py` addition**
- `get_latest_shadow_model()` - returns the SHADOW row with the highest
  `id` (most recently registered), or `None` if none exist.

**`inference/main.py` changes**
- Replace `LIVE = load_bundle(LIVE_MODEL)` / `SHADOW = load_bundle(SHADOW_MODEL)`
  with `LIVE = model_loader.load_live_bundle()` /
  `SHADOW = model_loader.load_shadow_bundle()`.
- Remove the direct `LIVE_MODEL` / `SHADOW_MODEL` -> HuggingFace lookup from
  the running app. Update the module docstring to describe the registry/S3
  flow and point at `scripts/seed_registry.py` for bootstrapping.

**New script `scripts/seed_registry.py`**
- One-time bootstrap, callable via `python -m scripts.seed_registry` (or
  directly).
- Reads `LIVE_MODEL` / `SHADOW_MODEL` env vars (same names/defaults as
  today) as the *source* HuggingFace models for seeding.
- Idempotent: if `registry.get_live_model()` already returns a row, prints a
  message and exits 0 without doing anything.
- Otherwise, for `(LIVE_MODEL, "v1", "LIVE")` and
  `(SHADOW_MODEL, "v2", "SHADOW")`:
  - Download processor + model from HuggingFace via `from_pretrained`.
  - `save_pretrained()` into `inference/data/models/<version>/` (the same
    path convention `model_loader` reads from - this also primes the local
    cache on the seeding machine).
  - `storage.upload_directory(local_dir, storage.model_s3_uri(version))`.
  - `registry.register_model(version, storage.model_s3_uri(version), status=...)`.
- Prints a summary of what was registered and uploaded.

## Data Flow & Error Handling

**Startup load (`model_loader.load_live_bundle()` / `load_shadow_bundle()`)**
1. Query the registry (`get_live_model()` / `get_latest_shadow_model()`).
2. If `None` -> raise `RuntimeError("No LIVE/SHADOW model registered. Run "
   "scripts/seed_registry.py.")`. The app fails to start with this message.
3. `local_dir = inference/data/models/<version>/`. If it doesn't exist or is
   missing `config.json`, call
   `storage.download_directory(storage_path, local_dir)`.
4. `load_bundle(str(local_dir))`, with `ModelBundle.name` set to the
   registry **version** (e.g. `"v1"`, `"v2"`) instead of an HF model id.

**API-visible behavior change**: today, `predictions.db`
(`live_model` / `shadow_model` columns) and the `/predict` response store the
HF model id (e.g. `"google/vit-base-patch16-224"`). After this change they
will store the registry version (e.g. `"v1"`). This ties every prediction to
a traceable registry entry, matching the "model versions are fully
traceable" goal in `local/HITL_phase2.md`.

**Error handling**
- Fail-fast applies symmetrically to LIVE and SHADOW.
- S3/network errors during download propagate as-is - the app fails to
  start.
- A corrupted/partial local cache would surface as an HF `OSError` from
  `from_pretrained`. No special recovery is implemented; the documented fix
  is to delete `inference/data/models/<version>/` and restart.

## Testing

**`features/environment.py` (`before_all`)** - must change because
`inference.main` now requires registry rows at import time:
- Before importing `inference.main`: call `db.init_db()` /
  `registry.init_registry()`, then register a LIVE `v1`
  (`s3://test-bucket/models/model_v1/`) and a SHADOW `v2`
  (`s3://test-bucket/models/model_v2/`).
- Patch `inference.storage.download_directory` to a no-op so
  `model_loader` never makes real S3 calls (the existing
  `AutoImageProcessor`/`AutoModelForImageClassification` `from_pretrained`
  mocks mean the empty local cache directory is never actually read).
- `before_scenario` continues to wipe `models` / `activity_log` per
  scenario - harmless, since `app_module.LIVE` / `SHADOW` are loaded once at
  import time and registry-feature scenarios create their own rows.

**`features/registry.feature` + `registry_steps.py`** - add scenarios for
`get_latest_shadow_model()`:
- Two SHADOW models registered -> returns the most recently registered one.
- No SHADOW model registered -> returns `None`.

**New `features/model_loader.feature` + `features/steps/model_loader_steps.py`**:
- No LIVE (or SHADOW) model in registry -> `RuntimeError`.
- Registry has a model but local cache is empty -> `download_directory` is
  called, then `load_bundle` runs against the local path.
- Local cache already populated (`config.json` present) ->
  `download_directory` is *not* called.

**New `features/seed_registry.feature` + `features/steps/seed_registry_steps.py`**:
- Fresh registry -> seeds `v1`/LIVE + `v2`/SHADOW, calls HF
  `from_pretrained` / `save_pretrained` (mocked) and
  `storage.upload_directory` (mocked) for each, registers both rows.
- Registry already has a LIVE model -> script is a no-op (idempotency).

All mocking follows the existing `storage.feature` pattern (patch
`_client` / `download_directory` / `upload_directory`, no real AWS calls).
No new dependencies are needed.

## Out of Scope / Known Limitations

- If a future promotion leaves the registry with no SHADOW model (e.g.
  `promote()` archives the only shadow without a new one being registered),
  `load_shadow_bundle()` will fail-fast on next restart. Acceptable for now
  since promotion automation (Phase 2.6) is explicitly deferred and the
  seeder always creates both `v1` and `v2`.
- The seeder is a one-shot bootstrap (idempotent no-op if a LIVE model
  already exists), not a general "register an arbitrary model" tool.
- Corrupted/partial local cache directories are not auto-recovered.
