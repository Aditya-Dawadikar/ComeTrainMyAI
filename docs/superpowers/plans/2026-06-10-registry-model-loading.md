# Registry + S3 Backed Model Loading, with Seeder Script Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace direct HuggingFace model loading in `inference/main.py` with loading from the model registry + S3, and add a `scripts/seed_registry.py` bootstrap script.

**Architecture:** A new `inference/model_loader.py` module loads `ModelBundle`s by querying `inference/registry.py` for the LIVE model and the most-recently-registered SHADOW model, downloading their artifacts from S3 (via `inference/storage.py`) into a local cache (`inference/data/models/<version>/`) if not already present, then loading them via `transformers`. `inference/main.py` calls `model_loader.load_live_bundle()` / `load_shadow_bundle()` at import time and fails fast (`RuntimeError`) if the registry has no LIVE/SHADOW model. `scripts/seed_registry.py` is a one-time, idempotent bootstrap script that downloads the current default HF models, uploads them to S3, and registers them as `v1` (LIVE) / `v2` (SHADOW).

**Tech Stack:** Python, FastAPI, transformers, boto3, sqlite3, behave (BDD tests), python-dotenv.

**Spec:** `docs/superpowers/specs/2026-06-10-registry-model-loading-design.md`

---

## File Structure

- **`inference/registry.py`** (modify) — add `get_latest_shadow_model()`.
- **`inference/model_loader.py`** (new) — `ModelBundle`, `model_dir()`, `load_bundle()`, `load_live_bundle()`, `load_shadow_bundle()`. Moves `ModelBundle`/`load_bundle` out of `main.py`.
- **`scripts/seed_registry.py`** (new) — idempotent bootstrap: seeds `v1`/LIVE and `v2`/SHADOW from `LIVE_MODEL`/`SHADOW_MODEL` HF models into S3 + the registry.
- **`inference/main.py`** (modify) — drop `LIVE_MODEL`/`SHADOW_MODEL`/`ModelBundle`/`load_bundle`, load `LIVE`/`SHADOW` via `model_loader`, update module docstring.
- **`features/registry.feature`** + **`features/steps/registry_steps.py`** (modify) — scenarios/steps for `get_latest_shadow_model()`, plus a shared `Given the registry is empty` no-op step.
- **`features/model_loader.feature`** + **`features/steps/model_loader_steps.py`** (new) — covers fail-fast + cache hit/miss behavior.
- **`features/seed_registry.feature`** + **`features/steps/seed_registry_steps.py`** (new) — covers fresh-seed + idempotency.
- **`features/environment.py`** (modify) — seed registry rows (`v1`/LIVE, `v2`/SHADOW) before importing `inference.main`, and patch `inference.storage.download_directory` to a no-op for the whole session.

---

### Task 1: `registry.get_latest_shadow_model()`

**Files:**
- Modify: `features/registry.feature`
- Modify: `features/steps/registry_steps.py`
- Modify: `inference/registry.py`

- [ ] **Step 1: Write the failing scenarios**

Append to `features/registry.feature` (after the final `Scenario: Listing activity across all models`, which ends at line 65):

```gherkin

  Scenario: Getting the most recently registered shadow model
    Given model version "v1" is registered with status "LIVE"
    And model version "v2" is registered with status "SHADOW"
    And model version "v3" is registered with status "SHADOW"
    When I get the latest shadow model
    Then the latest shadow model version is "v3"

  Scenario: Getting the latest shadow model when none exists
    Given model version "v1" is registered with status "LIVE"
    When I get the latest shadow model
    Then there is no latest shadow model
```

Append to `features/steps/registry_steps.py` (end of file, after `step_check_activity_includes`):

```python


@when("I get the latest shadow model")
def step_get_latest_shadow_model(context):
    context.latest_shadow_model = registry.get_latest_shadow_model()


@then('the latest shadow model version is "{version}"')
def step_check_latest_shadow_model_version(context, version):
    assert context.latest_shadow_model is not None
    assert context.latest_shadow_model["version"] == version, context.latest_shadow_model


@then("there is no latest shadow model")
def step_no_latest_shadow_model(context):
    assert context.latest_shadow_model is None, context.latest_shadow_model
```

- [ ] **Step 2: Run the new scenarios to verify they fail**

Run: `venv/Scripts/python -m behave features/registry.feature`
Expected: the two new scenarios error with `AttributeError: module 'inference.registry' has no attribute 'get_latest_shadow_model'`. The other 11 scenarios in this file still pass.

- [ ] **Step 3: Implement `get_latest_shadow_model()`**

In `inference/registry.py`, insert a new function immediately after `get_live_model()` (which currently ends at line 121 with `return dict(row) if row else None`, followed by two blank lines and `def list_models`):

```python
def get_latest_shadow_model() -> Optional[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM models WHERE status = 'SHADOW' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None
```

So the surrounding code reads:

```python
def get_live_model() -> Optional[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM models WHERE status = 'LIVE'").fetchone()
        return dict(row) if row else None


def get_latest_shadow_model() -> Optional[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM models WHERE status = 'SHADOW' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None


def list_models(status: Optional[str] = None) -> list[dict]:
```

- [ ] **Step 4: Run the scenarios again to verify they pass**

Run: `venv/Scripts/python -m behave features/registry.feature`
Expected: `13 scenarios passed, 0 failed, 0 skipped`.

- [ ] **Step 5: Commit**

```bash
git add inference/registry.py features/registry.feature features/steps/registry_steps.py
git commit -m "feat: add registry.get_latest_shadow_model()"
```

---

### Task 2: `inference/model_loader.py`

**Files:**
- Create: `inference/model_loader.py`
- Create: `features/model_loader.feature`
- Create: `features/steps/model_loader_steps.py`
- Modify: `features/steps/registry_steps.py` (add shared `Given the registry is empty` no-op step)

- [ ] **Step 1: Write the failing feature file**

Create `features/model_loader.feature`:

```gherkin
Feature: Model loader

  Scenario: Loading the live model bundle when no LIVE model is registered
    Given the registry is empty
    When I load the live model bundle
    Then a RuntimeError is raised

  Scenario: Loading the shadow model bundle when no SHADOW model is registered
    Given model version "v1" is registered with status "LIVE"
    When I load the shadow model bundle
    Then a RuntimeError is raised

  Scenario: Loading a registered live model downloads it when the local cache is empty
    Given model version "v1" is registered with status "LIVE"
    And the local model cache for "v1" is empty
    When I load the live model bundle
    Then the model is downloaded from S3
    And the loaded bundle name is "v1"

  Scenario: Loading a registered live model skips the download when the local cache is populated
    Given model version "v1" is registered with status "LIVE"
    And the local model cache for "v1" is populated
    When I load the live model bundle
    Then the model is not downloaded from S3
    And the loaded bundle name is "v1"
```

- [ ] **Step 2: Add the shared "registry is empty" step**

Append to `features/steps/registry_steps.py` (end of file):

```python


@given("the registry is empty")
def step_registry_is_empty(context):
    pass
```

This is intentionally a no-op: `before_scenario` (in `features/environment.py`) already wipes the `models` and `activity_log` tables before every scenario. The step exists purely to make the Given clause readable in feature files.

- [ ] **Step 3: Write the step definitions (will fail to import)**

Create `features/steps/model_loader_steps.py`:

```python
import shutil
from unittest.mock import patch

from behave import given, then, when

from inference import model_loader, storage


@given('the local model cache for "{version}" is empty')
def step_cache_empty(context, version):
    shutil.rmtree(model_loader.model_dir(version), ignore_errors=True)


@given('the local model cache for "{version}" is populated')
def step_cache_populated(context, version):
    cache_dir = model_loader.model_dir(version)
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "config.json").write_text("{}")


@when("I load the live model bundle")
def step_load_live_bundle(context):
    context.error = None
    with patch.object(storage, "download_directory") as mock_download:
        context.mock_download = mock_download
        try:
            context.bundle = model_loader.load_live_bundle()
        except RuntimeError as exc:
            context.error = exc


@when("I load the shadow model bundle")
def step_load_shadow_bundle(context):
    context.error = None
    with patch.object(storage, "download_directory") as mock_download:
        context.mock_download = mock_download
        try:
            context.bundle = model_loader.load_shadow_bundle()
        except RuntimeError as exc:
            context.error = exc


@then("the model is downloaded from S3")
def step_check_downloaded(context):
    assert context.mock_download.called, "expected download_directory to be called"


@then("the model is not downloaded from S3")
def step_check_not_downloaded(context):
    assert not context.mock_download.called, "expected download_directory not to be called"


@then('the loaded bundle name is "{name}"')
def step_check_bundle_name(context, name):
    assert context.bundle.name == name, context.bundle.name
```

The `@then("a RuntimeError is raised")` step used above already exists in `features/steps/storage_steps.py` and is reused as-is.

- [ ] **Step 4: Run to verify it fails**

Run: `venv/Scripts/python -m behave features/model_loader.feature`
Expected: fails at collection with `ModuleNotFoundError: No module named 'inference.model_loader'`.

- [ ] **Step 5: Implement `inference/model_loader.py`**

Create `inference/model_loader.py`:

```python
"""Loads LIVE/SHADOW model bundles from the model registry + S3.

Models must be registered via scripts/seed_registry.py before the
inference service can start - there is no HuggingFace fallback.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from transformers import AutoImageProcessor, AutoModelForImageClassification

from . import registry, storage


@dataclass
class ModelBundle:
    name: str
    processor: AutoImageProcessor
    model: AutoModelForImageClassification


def model_dir(version: str) -> Path:
    data_dir = Path(os.environ.get("INFERENCE_DATA_DIR", str(Path(__file__).parent / "data")))
    return data_dir / "models" / version


def load_bundle(name: str) -> ModelBundle:
    processor = AutoImageProcessor.from_pretrained(name)
    model = AutoModelForImageClassification.from_pretrained(name)
    model.eval()
    return ModelBundle(name=name, processor=processor, model=model)


def _ensure_local_copy(version: str, storage_path: str) -> Path:
    local_dir = model_dir(version)
    if not (local_dir / "config.json").exists():
        local_dir.mkdir(parents=True, exist_ok=True)
        storage.download_directory(storage_path, local_dir)
    return local_dir


def load_live_bundle() -> ModelBundle:
    record = registry.get_live_model()
    if record is None:
        raise RuntimeError(
            "No LIVE model registered. Run scripts/seed_registry.py to bootstrap the registry."
        )
    local_dir = _ensure_local_copy(record["version"], record["storage_path"])
    bundle = load_bundle(str(local_dir))
    bundle.name = record["version"]
    return bundle


def load_shadow_bundle() -> ModelBundle:
    record = registry.get_latest_shadow_model()
    if record is None:
        raise RuntimeError(
            "No SHADOW model registered. Run scripts/seed_registry.py to bootstrap the registry."
        )
    local_dir = _ensure_local_copy(record["version"], record["storage_path"])
    bundle = load_bundle(str(local_dir))
    bundle.name = record["version"]
    return bundle
```

`model_dir()` reads `INFERENCE_DATA_DIR` at call time (not at import time) so it correctly picks up the temp directory that `features/environment.py` sets in `before_all` regardless of module import order.

- [ ] **Step 6: Run to verify it passes**

Run: `venv/Scripts/python -m behave features/model_loader.feature`
Expected: `4 scenarios passed, 0 failed, 0 skipped`.

- [ ] **Step 7: Run the full suite to check for regressions**

Run: `venv/Scripts/python -m behave`
Expected: all features pass (0 failed). `inference.main` is unchanged so far and still loads models directly from HuggingFace.

- [ ] **Step 8: Commit**

```bash
git add inference/model_loader.py features/model_loader.feature features/steps/model_loader_steps.py features/steps/registry_steps.py
git commit -m "feat: add model_loader for registry+S3 backed model bundles"
```

---

### Task 3: `scripts/seed_registry.py`

**Files:**
- Create: `scripts/seed_registry.py`
- Create: `features/seed_registry.feature`
- Create: `features/steps/seed_registry_steps.py`

- [ ] **Step 1: Write the failing feature file**

Create `features/seed_registry.feature`:

```gherkin
Feature: Registry seeder script

  Background:
    Given the S3 bucket is configured as "test-bucket"

  Scenario: Seeding an empty registry registers the default LIVE and SHADOW models
    Given the registry is empty
    When I run the registry seeder
    Then the registry has a "LIVE" model with version "v1"
    And the registry has a "SHADOW" model with version "v2"
    And the seeder uploaded 2 model directories to S3

  Scenario: Seeding a registry that already has a LIVE model is a no-op
    Given model version "v0" is registered with status "LIVE"
    When I run the registry seeder
    Then the seeder uploaded 0 model directories to S3
    And the registry has a "LIVE" model with version "v0"
```

`Given the S3 bucket is configured as "..."` is the existing step from `features/steps/storage_steps.py`. `Given the registry is empty` and `Given model version "..." is registered with status "..."` are the existing steps from `features/steps/registry_steps.py`.

- [ ] **Step 2: Write the step definitions (will fail to import)**

Create `features/steps/seed_registry_steps.py`:

```python
from unittest.mock import patch

from behave import then, when

from inference import registry
from scripts import seed_registry


@when("I run the registry seeder")
def step_run_seeder(context):
    with patch.object(seed_registry.storage, "upload_directory") as mock_upload:
        context.mock_upload = mock_upload
        seed_registry.main()


@then('the registry has a "{status}" model with version "{version}"')
def step_check_registry_has(context, status, version):
    versions = [m["version"] for m in registry.list_models(status=status)]
    assert version in versions, versions


@then("the seeder uploaded {count:d} model directories to S3")
def step_check_upload_count(context, count):
    assert context.mock_upload.call_count == count, context.mock_upload.call_args_list
```

- [ ] **Step 3: Run to verify it fails**

Run: `venv/Scripts/python -m behave features/seed_registry.feature`
Expected: fails at collection with `ModuleNotFoundError: No module named 'scripts'` (or `'scripts.seed_registry'`).

- [ ] **Step 4: Implement `scripts/seed_registry.py`**

Create `scripts/seed_registry.py`:

```python
"""One-time bootstrap: seed the model registry + S3 with the default models.

Run with:
    python -m scripts.seed_registry

Reads LIVE_MODEL / SHADOW_MODEL (same env var names/defaults used
previously by inference/main.py) as the source HuggingFace models,
downloads them, uploads them to S3, and registers them in the model
registry as v1 (LIVE) and v2 (SHADOW).

No-op if a LIVE model is already registered.
"""

import os

from dotenv import load_dotenv
from transformers import AutoImageProcessor, AutoModelForImageClassification

from inference import db, model_loader, registry, storage

load_dotenv()

LIVE_MODEL = os.environ.get("LIVE_MODEL", "google/vit-base-patch16-224")
SHADOW_MODEL = os.environ.get("SHADOW_MODEL", "google/vit-base-patch16-384")


def _seed_one(hf_model: str, version: str, status: str) -> None:
    local_dir = model_loader.model_dir(version)
    local_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoImageProcessor.from_pretrained(hf_model)
    model = AutoModelForImageClassification.from_pretrained(hf_model)
    processor.save_pretrained(local_dir)
    model.save_pretrained(local_dir)

    s3_uri = storage.model_s3_uri(version)
    storage.upload_directory(local_dir, s3_uri)
    registry.register_model(version, s3_uri, status=status)
    print(f"Registered {version} ({status}) from {hf_model} -> {s3_uri}")


def main() -> None:
    db.init_db()
    registry.init_registry()

    if registry.get_live_model() is not None:
        print("A LIVE model is already registered; nothing to do.")
        return

    _seed_one(LIVE_MODEL, "v1", "LIVE")
    _seed_one(SHADOW_MODEL, "v2", "SHADOW")


if __name__ == "__main__":
    main()
```

`scripts/` has no `__init__.py`, matching the existing `inference/` package, which also has none. `features/environment.py` already adds the project root to `sys.path`, so `from scripts import seed_registry` resolves the same way `from inference import storage` does in `features/steps/storage_steps.py`.

- [ ] **Step 5: Run to verify it passes**

Run: `venv/Scripts/python -m behave features/seed_registry.feature`
Expected: `2 scenarios passed, 0 failed, 0 skipped`.

- [ ] **Step 6: Run the full suite to check for regressions**

Run: `venv/Scripts/python -m behave`
Expected: all features pass (0 failed).

- [ ] **Step 7: Commit**

```bash
git add scripts/seed_registry.py features/seed_registry.feature features/steps/seed_registry_steps.py
git commit -m "feat: add scripts/seed_registry.py to bootstrap the model registry"
```

---

### Task 4: Wire `inference/main.py` to the model registry

**Files:**
- Modify: `features/environment.py`
- Modify: `inference/main.py`

This task changes both files together: `main.py` will require registry rows and a mocked `download_directory` at import time, and `environment.py` is what provides both for the test suite. Changing only one half would either do nothing (environment.py first) or break every scenario at `before_all` (main.py first), so they're combined into one task with one verification step.

- [ ] **Step 1: Update `features/environment.py`**

Replace the full contents of `features/environment.py` with:

```python
"""Behave environment: isolates storage and mocks model loading/inference."""

import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure the project root (parent of features/) is importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def before_all(context):
    context.tmp_data_dir = tempfile.mkdtemp(prefix="inference-test-")
    os.environ["INFERENCE_DATA_DIR"] = context.tmp_data_dir

    context.processor_patcher = patch(
        "transformers.AutoImageProcessor.from_pretrained", return_value=MagicMock()
    )
    context.model_patcher = patch(
        "transformers.AutoModelForImageClassification.from_pretrained",
        return_value=MagicMock(),
    )
    context.processor_patcher.start()
    context.model_patcher.start()

    from inference import db, registry, storage

    context.download_patcher = patch.object(storage, "download_directory")
    context.download_patcher.start()

    db.init_db()
    registry.init_registry()
    registry.register_model("v1", "s3://test-bucket/models/model_v1/", status="LIVE")
    registry.register_model("v2", "s3://test-bucket/models/model_v2/", status="SHADOW")

    from inference import main as app_module

    def fake_run_inference(bundle, image):
        if bundle is app_module.LIVE:
            return {"class": "cat", "confidence": 0.91, "model": bundle.name}
        return {"class": "kitten", "confidence": 0.77, "model": bundle.name}

    context.run_inference_patcher = patch.object(
        app_module, "run_inference", side_effect=fake_run_inference
    )
    context.run_inference_patcher.start()

    context.app_module = app_module

    from fastapi.testclient import TestClient

    context.client = TestClient(app_module.app)


def before_scenario(context, scenario):
    db = context.app_module.db
    with sqlite3.connect(db.DB_PATH) as conn:
        conn.execute("DELETE FROM predictions")
        conn.execute("DELETE FROM models")
        conn.execute("DELETE FROM activity_log")

    for image_file in context.app_module.IMAGES_DIR.glob("*"):
        image_file.unlink()

    context.model_ids = {}
    context.error = None


def after_all(context):
    context.run_inference_patcher.stop()
    context.download_patcher.stop()
    context.model_patcher.stop()
    context.processor_patcher.stop()
    shutil.rmtree(context.tmp_data_dir, ignore_errors=True)
```

Two changes from the previous version:
- `before_all` now patches `inference.storage.download_directory` to a no-op (`context.download_patcher`, started before `inference.main` is imported and stopped in `after_all`), and registers a `v1`/LIVE and `v2`/SHADOW model in the registry before importing `inference.main`.
- `after_all` stops `context.download_patcher`.

- [ ] **Step 2: Run the full suite to confirm no regressions yet**

Run: `venv/Scripts/python -m behave`
Expected: all features pass (0 failed). `inference.main` still loads models directly from HuggingFace at this point, so the new registry rows and the `download_directory` patch are inert.

- [ ] **Step 3: Update `inference/main.py`**

Replace the file's docstring, imports, and model-loading block (currently lines 1-61, ending right before `def run_inference`) with the version below. Everything from `def run_inference` onward (the rest of the file, lines 64-184 in the old version) is unchanged except for the type annotation on `run_inference`'s `bundle` parameter.

Old (lines 1-73):

```python
"""FastAPI server exposing live and shadow ViT image classifiers.

Run with:
    uvicorn inference.main:app --reload

Configure models via environment variables:
    LIVE_MODEL   (default: google/vit-base-patch16-224)
    SHADOW_MODEL (default: google/vit-base-patch16-384)

Environment variables can also be set via a .env file in the project root.
See .env.example for the full list of supported variables.
"""

import asyncio
import io
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from transformers import AutoImageProcessor, AutoModelForImageClassification

from . import db, registry

LIVE_MODEL = os.environ.get("LIVE_MODEL", "google/vit-base-patch16-224")
SHADOW_MODEL = os.environ.get("SHADOW_MODEL", "google/vit-base-patch16-384")

DATA_DIR = Path(os.environ.get("INFERENCE_DATA_DIR", str(Path(__file__).parent / "data")))
IMAGES_DIR = DATA_DIR / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
db.init_db()
registry.init_registry()

app = FastAPI(title="ViT Image Classifier",
              docs_url="/docs",
              redoc_url="/redoc")

torch.set_grad_enabled(False)


@dataclass
class ModelBundle:
    name: str
    processor: AutoImageProcessor
    model: AutoModelForImageClassification


def load_bundle(name: str) -> ModelBundle:
    processor = AutoImageProcessor.from_pretrained(name)
    model = AutoModelForImageClassification.from_pretrained(name)
    model.eval()
    return ModelBundle(name=name, processor=processor, model=model)


LIVE = load_bundle(LIVE_MODEL)
SHADOW = load_bundle(SHADOW_MODEL)


def run_inference(bundle: ModelBundle, image: Image.Image) -> dict:
```

New:

```python
"""FastAPI server exposing live and shadow ViT image classifiers.

Run with:
    uvicorn inference.main:app --reload

Models are loaded from the model registry + S3 (see inference/registry.py,
inference/storage.py and inference/model_loader.py). Before running for the
first time, bootstrap the registry with:

    python -m scripts.seed_registry

Environment variables can be set via a .env file in the project root.
See .env.example for the full list of supported variables.
"""

import asyncio
import io
import os
import uuid
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from . import db, model_loader, registry

DATA_DIR = Path(os.environ.get("INFERENCE_DATA_DIR", str(Path(__file__).parent / "data")))
IMAGES_DIR = DATA_DIR / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
db.init_db()
registry.init_registry()

app = FastAPI(title="ViT Image Classifier",
              docs_url="/docs",
              redoc_url="/redoc")

torch.set_grad_enabled(False)


LIVE = model_loader.load_live_bundle()
SHADOW = model_loader.load_shadow_bundle()


def run_inference(bundle: model_loader.ModelBundle, image: Image.Image) -> dict:
```

The rest of `inference/main.py` (the `run_inference` body, pydantic models, and all routes from `FeedbackRequest` through `delete_feedback`) is unchanged.

- [ ] **Step 4: Run the full suite to verify everything passes with the new wiring**

Run: `venv/Scripts/python -m behave`
Expected: all features pass (0 failed). `app_module.LIVE.name == "v1"` and `app_module.SHADOW.name == "v2"` (registry versions, not HF model ids) — `/predict` responses and `predictions.db` rows now record `"v1"`/`"v2"` in the `model` fields.

- [ ] **Step 5: Manually sanity-check the fail-fast path**

Run: `venv/Scripts/python -c "from inference import main"`
Expected: raises `RuntimeError: No LIVE model registered. Run scripts/seed_registry.py to bootstrap the registry.` — this is the real (non-test) registry, which is empty until `scripts/seed_registry.py` has been run. This confirms the fail-fast behavior described in the spec works outside of the mocked test environment.

- [ ] **Step 6: Commit**

```bash
git add features/environment.py inference/main.py
git commit -m "feat: load LIVE/SHADOW models from the registry instead of HuggingFace"
```

---

## After implementation

Once all 4 tasks are complete, the inference service requires `python -m scripts.seed_registry` to be run once (with real AWS credentials and `S3_BUCKET_NAME` configured in `.env`) before `uvicorn inference.main:app` will start successfully outside of tests.
