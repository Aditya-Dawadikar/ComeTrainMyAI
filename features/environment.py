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

# Set before any step module is imported. Behave loads this environment
# module (load_hooks) before features/steps/*.py (load_step_definitions),
# and several step modules import inference.db/registry (directly or via
# inference.registry/model_loader/scripts.seed_registry) at module level.
# Those imports compute DATA_DIR/DB_PATH from INFERENCE_DATA_DIR once and
# cache it - if it isn't set yet at that point, tests read/write the real
# inference/data/predictions.db instead of this temp directory.
_TMP_DATA_DIR = tempfile.mkdtemp(prefix="inference-test-")
os.environ["INFERENCE_DATA_DIR"] = _TMP_DATA_DIR


def before_all(context):
    context.tmp_data_dir = _TMP_DATA_DIR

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

    db.init_db()
    registry.init_registry()
    registry.register_model("v1", "s3://test-bucket/models/model_v1/", status="LIVE")
    registry.register_model("v2", "s3://test-bucket/models/model_v2/", status="SHADOW")

    with patch.object(storage, "download_directory"):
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
    context.model_patcher.stop()
    context.processor_patcher.stop()
    shutil.rmtree(context.tmp_data_dir, ignore_errors=True)
