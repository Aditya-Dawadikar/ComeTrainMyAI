"""FastAPI server exposing live and shadow ViT image classifiers.

Run with:
    uvicorn inference.main:app --reload

Configure models via environment variables:
    LIVE_MODEL   (default: google/vit-base-patch16-224)
    SHADOW_MODEL (default: google/vit-base-patch16-384)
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

from . import db

LIVE_MODEL = os.environ.get("LIVE_MODEL", "google/vit-base-patch16-224")
SHADOW_MODEL = os.environ.get("SHADOW_MODEL", "google/vit-base-patch16-384")

DATA_DIR = Path(os.environ.get("INFERENCE_DATA_DIR", str(Path(__file__).parent / "data")))
IMAGES_DIR = DATA_DIR / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
db.init_db()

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
    inputs = bundle.processor(images=image, return_tensors="pt")
    outputs = bundle.model(**inputs)
    probs = torch.softmax(outputs.logits, dim=-1)[0]
    predicted_idx = int(probs.argmax().item())
    return {
        "class": bundle.model.config.id2label[predicted_idx],
        "confidence": probs[predicted_idx].item(),
        "model": bundle.name,
    }


class FeedbackRequest(BaseModel):
    correct_label: str
    notes: Optional[str] = None


class BatchFeedbackItem(BaseModel):
    id: int
    correct_label: str
    notes: Optional[str] = None


class BatchFeedbackRequest(BaseModel):
    items: list[BatchFeedbackItem]


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image")

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Could not read image file")

    live_result, shadow_result = await asyncio.gather(
        asyncio.to_thread(run_inference, LIVE, image),
        asyncio.to_thread(run_inference, SHADOW, image),
    )

    image_filename = f"{uuid.uuid4().hex}.png"
    image.save(IMAGES_DIR / image_filename, format="PNG")
    prediction_id = db.insert_prediction(
        f"data/images/{image_filename}", live_result, shadow_result
    )

    return {"id": prediction_id, "live": live_result, "shadow": shadow_result}


def _format_prediction(record: dict) -> dict:
    return {
        "id": record["id"],
        "created_at": record["created_at"],
        "image_path": record["image_path"],
        "live": {
            "model": record["live_model"],
            "class": record["live_class"],
            "confidence": record["live_confidence"],
        },
        "shadow": {
            "model": record["shadow_model"],
            "class": record["shadow_class"],
            "confidence": record["shadow_confidence"],
        },
        "feedback": {
            "correct_label": record["correct_label"],
            "notes": record["feedback_notes"],
            "feedback_at": record["feedback_at"],
        },
    }


@app.get("/feedback")
async def list_feedback(has_feedback: Optional[bool] = None):
    return [_format_prediction(record) for record in db.list_predictions(has_feedback=has_feedback)]


@app.post("/feedback/batch")
async def batch_feedback(body: BatchFeedbackRequest):
    results = []
    for item in body.items:
        updated = db.add_feedback(item.id, item.correct_label, item.notes)
        results.append({"id": item.id, "status": "ok" if updated else "not_found"})
    return {"results": results}


@app.get("/feedback/{prediction_id}")
async def get_feedback(prediction_id: int):
    record = db.get_prediction(prediction_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Prediction not found")
    return {
        "id": record["id"],
        "feedback": {
            "correct_label": record["correct_label"],
            "notes": record["feedback_notes"],
            "feedback_at": record["feedback_at"],
        },
    }


@app.post("/feedback/{prediction_id}")
async def feedback(prediction_id: int, body: FeedbackRequest):
    updated = db.add_feedback(prediction_id, body.correct_label, body.notes)
    if not updated:
        raise HTTPException(status_code=404, detail="Prediction not found")
    return {"status": "ok"}


@app.delete("/feedback/{prediction_id}")
async def delete_feedback(prediction_id: int):
    record = db.delete_prediction(prediction_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Prediction not found")
    image_path = Path(__file__).parent / record["image_path"]
    image_path.unlink(missing_ok=True)
    return {"status": "deleted"}
