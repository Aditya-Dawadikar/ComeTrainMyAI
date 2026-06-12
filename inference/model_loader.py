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
