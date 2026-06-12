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
