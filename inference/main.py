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
from dataclasses import dataclass

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from transformers import AutoImageProcessor, AutoModelForImageClassification

LIVE_MODEL = os.environ.get("LIVE_MODEL", "google/vit-base-patch16-224")
SHADOW_MODEL = os.environ.get("SHADOW_MODEL", "google/vit-base-patch16-384")

app = FastAPI(title="ViT Image Classifier")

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

    return {"live": live_result, "shadow": shadow_result}
