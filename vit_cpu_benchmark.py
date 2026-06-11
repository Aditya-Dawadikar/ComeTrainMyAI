"""Benchmark ViT image classification inference time on CPU.

Usage:
    python vit_cpu_benchmark.py [--image PATH_OR_URL] [--model MODEL_ID] [--runs N]

If no image is given, a sample image is downloaded automatically.
"""

import argparse
import io
import time

import requests
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

DEFAULT_IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"  # two cats


def load_image(source: str) -> Image.Image:
    if source.startswith("http://") or source.startswith("https://"):
        resp = requests.get(source, timeout=30)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")
    return Image.open(source).convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=DEFAULT_IMAGE_URL, help="Path or URL to an image")
    parser.add_argument("--model", default="google/vit-base-patch16-224", help="HF model id")
    parser.add_argument("--runs", type=int, default=10, help="Number of timed inference runs")
    args = parser.parse_args()

    device = torch.device("cpu")
    torch.set_grad_enabled(False)

    print(f"Loading model '{args.model}' ...")
    t0 = time.perf_counter()
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForImageClassification.from_pretrained(args.model)
    model.to(device).eval()
    load_time = time.perf_counter() - t0
    print(f"Model + processor load time: {load_time:.3f}s")

    print(f"Loading image '{args.image}' ...")
    image = load_image(args.image)
    inputs = processor(images=image, return_tensors="pt")

    # Warmup run (excluded from timing) so caches/threads are warm.
    model(**inputs)

    times = []
    for _ in range(args.runs):
        start = time.perf_counter()
        outputs = model(**inputs)
        times.append(time.perf_counter() - start)

    avg_time = sum(times) / len(times)
    logits = outputs.logits
    predicted_idx = logits.argmax(-1).item()
    predicted_label = model.config.id2label[predicted_idx]
    confidence = torch.softmax(logits, dim=-1)[0, predicted_idx].item()

    print(f"\nPredicted class: {predicted_label} (confidence: {confidence:.4f})")
    print(f"Inference runs: {args.runs}")
    print(f"Per-run times (s): {[f'{t:.4f}' for t in times]}")
    print(f"Average inference time: {avg_time * 1000:.2f} ms")
    print(f"Min / Max: {min(times) * 1000:.2f} ms / {max(times) * 1000:.2f} ms")


if __name__ == "__main__":
    main()
