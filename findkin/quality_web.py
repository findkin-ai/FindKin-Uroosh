"""Standalone local image-condition assessment and saved research evidence."""
from __future__ import annotations

import csv
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import logging
import math
from pathlib import Path
from time import perf_counter

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "TARGET_DRIVEN_DNN_RESEARCH"
FREEZE_SHA256 = "01d419db1b22b9f9cdbd22e836909748652ba34dda1eec056f81499c37d5761d"
RUN = "R6-seed42"
LABELS = ("Clean", "Blur", "Low light", "JPEG compression", "Occlusion")
ARMS = {"R0": "Ordinary residual", "R1": "Multi-severity residual",
        "R5": "Multi-scale residual", "R6": "192 px residual"}
SEEDS = (42, 123, 2026)
ADVICE = (
    "Keep the original file if the subject and important details are clearly visible.",
    "Steady the camera and focus on the subject. Retake the photo if possible.",
    "Use more even lighting and avoid strong backlight. Check that important details are visible.",
    "Use the original image or export at higher quality. Avoid repeated saves and compressed copies.",
    "Move obstructions out of the frame when safe, and check that the subject is clearly visible.",
)
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 16_000_000
LOGGER = logging.getLogger(__name__)
router = APIRouter(prefix="/api/quality", tags=["image-quality research"])


class ResidualBlock(nn.Module):
    """Match the frozen R6 state layout used by the full development trainer."""

    def __init__(self, channels: int, width: int, stride: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, width, 3, stride, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, 1, 1, bias=False),
            nn.BatchNorm2d(width),
        )
        self.skip = nn.Identity() if channels == width and stride == 1 else nn.Sequential(
            nn.Conv2d(channels, width, 1, stride, bias=False), nn.BatchNorm2d(width)
        )

    def forward(self, inputs):
        return torch.relu(self.block(inputs) + self.skip(inputs))


def residual_model():
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
        ResidualBlock(16, 16, 1), ResidualBlock(16, 24, 2), ResidualBlock(24, 40, 2),
        nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Dropout(0.0), nn.Linear(360, 5),
    )


def read_json(path):
    return json.loads(path.read_bytes())


def verified_freeze(package):
    folder = package / "09_Reproducibility" / "final"
    raw = (folder / "freeze.json").read_bytes()
    if sha256(raw).hexdigest() != FREEZE_SHA256:
        raise ValueError("Unexpected image-quality freeze digest")
    freeze = json.loads(raw)
    receipt = read_json(folder / "opening-receipt.json")
    if freeze["selected_arm"] != "R6" or receipt["freeze_sha256"] != FREEZE_SHA256:
        raise ValueError("Image-quality provenance does not match the selected study")
    return freeze


@lru_cache(maxsize=1)
def load_assessor(package: Path):
    freeze = verified_freeze(package)
    entry = next(row for row in freeze["fits"] if row["id"] == RUN)
    raw = (package / "04_Checkpoints" / RUN / "best.pt").read_bytes()
    if sha256(raw).hexdigest() != entry["checkpoint_sha256"] or len(raw) != entry["checkpoint_bytes"]:
        raise ValueError("Image-quality checkpoint verification failed")
    if entry["side_px"] != 192 or not math.isfinite(entry["temperature"]) or entry["temperature"] <= 0:
        raise ValueError("Invalid image-quality preprocessing or temperature")
    model = residual_model()
    model.load_state_dict(torch.load(BytesIO(raw), map_location="cpu", weights_only=True))
    model.eval().requires_grad_(False)
    meta = {"seed": entry["seed"], "checkpoint": entry["checkpoint_sha256"], "size": 192,
            "temperature": entry["temperature"], "parameters": entry["parameters"], "classes": LABELS}
    return model, meta


def prepare(raw: bytes):
    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Choose an image with at most 16 megapixels.")
            if min(image.size) < 16 or getattr(image, "n_frames", 1) != 1:
                raise HTTPException(422, "Choose one still image at least 16 × 16 pixels.")
            crop = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (192, 192),
                                Image.Resampling.LANCZOS)
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Choose an image with at most 16 megapixels.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(422, "The image could not be decoded. Choose a valid JPEG or PNG.") from exc
    batch = np.asarray(crop)[None].copy()
    return torch.from_numpy(batch).permute(0, 3, 1, 2).float().div_(255)


@torch.inference_mode()
def assess(raw, model, meta):
    started = perf_counter()
    probabilities = (model(prepare(raw)).double()[0] / meta["temperature"]).softmax(0)
    index = int(probabilities.argmax())
    return {"condition": LABELS[index], "confidence": float(probabilities[index]), "advice": ADVICE[index],
            "probabilities": [{"condition": name, "value": float(value)}
                              for name, value in zip(LABELS, probabilities)],
            "latency_ms": (perf_counter() - started) * 1000, "seed": meta["seed"]}


def csv_rows(path, text_fields):
    parsed = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            values = {key: (value if key in text_fields else (float(value) if value else None))
                      for key, value in row.items()}
            parsed.append(values)
    return parsed


@lru_cache(maxsize=1)
def load_study(package: Path):
    freeze = verified_freeze(package)
    paper = read_json(package / "09_Reproducibility" / "final" / "metrics.json")
    if paper["freeze_sha256"] != FREEZE_SHA256 or paper["logical_predictions"] != 36000:
        raise ValueError("Image-quality saved results do not match the freeze")
    runs = {}
    for arm in ARMS:
        for seed in SEEDS:
            ident = f"{arm}-seed{seed}"
            history = read_json(package / "05_Training_and_Configurations" / ident / "history.json")
            curves = []
            for row in history:
                def compact(phase):
                    return {key: phase[key] for key in ("loss_ce", "accuracy", "macro_precision", "macro_recall", "macro_f1")}
                curves.append({"epoch": row["epoch"], "lr": row["learning_rate"],
                               "train": compact(row["train_ordinary"]),
                               "selection": {name: compact(datum) for name, datum in row["selection"].items()}})
            runs[ident] = {"metrics": paper["results"][ident], "history": curves}
    metrics = package / "03_Metrics"
    return {"models": ARMS, "seeds": SEEDS, "regimes": tuple(freeze["regimes"]), "labels": LABELS,
            "runs": runs, "summary": csv_rows(metrics / "three-seed-comparison.csv", {"arm", "regime"}),
            "efficiency": csv_rows(metrics / "efficiency-per-run.csv", {"arm", "timing_partition"}),
            "pareto": csv_rows(metrics / "pareto.csv", {"arm", "dominated_by"}),
            "ablations": csv_rows(metrics / "development" / "matched-effects.csv", {"arm", "parent", "regime"}),
            "targets": csv_rows(metrics / "R6-target-achievement.csv", {"target", "scope", "criterion", "status"}),
            "originals": freeze["final_n_originals"], "fit_calibration_originals": freeze["calibration"]["sources"]}


def available(loader):
    try:
        return loader(PACKAGE)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, StopIteration) as exc:
        LOGGER.warning("Image-quality artifact unavailable", exc_info=True)
        raise HTTPException(503, "The verified image-quality research bundle is unavailable.") from exc


@router.get("/model")
def model_info():
    return available(load_assessor)[1]


@router.post("/assessment")
async def assessment(request: Request):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Choose a JPEG or PNG no larger than 8 MiB.")
        body.extend(chunk)
    if not body:
        raise HTTPException(422, "Choose an image first.")
    def process():
        model, meta = available(load_assessor)
        return assess(body, model, meta)
    return await run_in_threadpool(process)


@router.get("/study")
def study():
    return available(load_study)


@router.get("/gradcam/{arm}")
def gradcam(arm: str):
    if arm not in ARMS:
        raise HTTPException(404, "No attribution is available for that model.")
    path = PACKAGE / "06_Figures" / "11_GradCAM" / f"{arm}-seed42.png"
    if not path.is_file():
        raise HTTPException(404, "The saved attribution figure is unavailable.")
    return FileResponse(path, media_type="image/png")
