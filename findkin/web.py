"""Local research interface for the verified FindKin development bundle."""
import asyncio
from contextlib import asynccontextmanager
from hashlib import sha256
from io import BytesIO
import logging
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal
import json

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool
import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
import torch

from findkin.case_monitor import interval_seconds, run_monitor
from findkin.case_routes import router as case_router
from findkin.case_store import Workspace, demo_enabled, workspace_root
from findkin.config import FindKinConfig
from findkin.data import CelebADataset
from findkin.lfw_visuals import cosine_cam
from findkin.models import FindKinEmbedding
from findkin.demo_inference import load_gallery, prepare_face, rank_candidates
from findkin.robustness import corruption
from findkin.web_evidence import load_evidence
from findkin.quality_web import router as quality_router


ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "web" / "dist"
BUNDLE = ROOT / "outputs/lfw-tuning-v2/demo"
FREEZE_SHA256 = "520351a25276f3a8878596b07851b0b1213966bf83582bec0cffc65bc455992d"
CHECKPOINT_SHA256 = "9e76c89342ee49553e4c52212892c9527692c46e2fb08317fbede3bc25abc036"
GALLERY_SHA256 = "e9fe34e7b2e962cd9163ce57c820a72e58c8ed5a643f592d3242610f41caac05"
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 16_000_000
LOGGER = logging.getLogger(__name__)


def verify_bytes(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Artifact digest mismatch: {path.name}")
    return raw


def tensor_image(tensor):
    return Image.fromarray((tensor.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype("uint8"))


def encode(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def inline(image):
    from base64 import b64encode
    return "data:image/png;base64," + b64encode(encode(image)).decode("ascii")


def decode(raw):
    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as source:
            if source.width * source.height > MAX_PIXELS:
                raise HTTPException(413, "Choose an image with at most 16 megapixels.")
            if min(source.size) < 16 or getattr(source, "n_frames", 1) != 1:
                raise HTTPException(422, "Use one still image at least 16 × 16 pixels.")
            return source.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Choose an image with at most 16 megapixels.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(422, "The image could not be decoded. Use a valid JPEG or PNG.") from exc


class Prototype:
    def __init__(self):
        config = FindKinConfig.load(BUNDLE / "config.json")
        point = json.loads((BUNDLE / "operating-point.json").read_bytes())
        frozen = json.loads(verify_bytes(ROOT / "results/lfw/tuning-v2/freeze.json", FREEZE_SHA256))
        chosen = frozen["selected"]
        self.cutoff = float(chosen["operating"]["cutoff"])
        if (point["partition"] != "validation" or point["freeze_sha256"] != FREEZE_SHA256
                or point["checkpoint_sha256"] != CHECKPOINT_SHA256
                or chosen["checkpoint_sha256"] != CHECKPOINT_SHA256
                or point["models"]["trained_cnn"]["threshold"] != self.cutoff
                or config.reject_threshold != self.cutoff or not -1 <= self.cutoff <= 1
                or (config.image_size, config.embedding_dim, config.spatial_bins) != (64, 128, 2)
                or point["manifest_sha256"] != config.lfw_manifest_sha256
                or frozen["development_manifest_sha256"] != config.lfw_manifest_sha256):
            raise ValueError("Unexpected configuration or operating point")
        model_bytes = verify_bytes(BUNDLE / "findkin_embedding.pt", CHECKPOINT_SHA256)
        if point["gallery_sha256"] != GALLERY_SHA256:
            raise ValueError("Unexpected development gallery digest")
        gallery_bytes = verify_bytes(BUNDLE / "gallery.npz", GALLERY_SHA256)
        self.vectors, self.labels = load_gallery(BytesIO(gallery_bytes), config.embedding_dim)
        if sorted(np.unique(self.labels, return_counts=True)[1]) != [2] * 40:
            raise ValueError("Invalid development gallery membership")

        self.image_size = config.image_size
        manifest_path = ROOT / config.lfw_manifest
        manifest = json.loads(verify_bytes(manifest_path, config.lfw_manifest_sha256))
        gallery = CelebADataset(manifest_path, ROOT / config.lfw_root, 144, "val_gallery", manifest=manifest)
        examples = CelebADataset(manifest_path, ROOT / config.lfw_root, 144, "val", manifest=manifest)
        model_examples = CelebADataset(manifest_path, ROOT / config.lfw_root, self.image_size, "val", manifest=manifest)
        if not np.array_equal(self.labels, [row["identity"] for row in gallery.records]):
            raise ValueError("Gallery cache row labels differ from the development manifest")

        self.model = FindKinEmbedding(config.embedding_dim, spatial_bins=config.spatial_bins)
        self.model.load_state_dict(torch.load(BytesIO(model_bytes), map_location="cpu", weights_only=True))
        self.model.eval()
        self.lock = Lock()
        rng_ids = sorted(set(int(label) for label in self.labels))
        self.ids = {label: f"FK-{index:03}" for index, label in enumerate(rng_ids, start=1)}
        cached_images = []
        for index in range(len(gallery)):
            tensor, _, _ = gallery[index]
            cached_images.append(encode(tensor_image(tensor)))
        self.thumbnails = tuple(cached_images)

        # Keep a small, deterministic set of identity-distinct demonstration probes.
        self.examples = {}
        for index, row in enumerate(examples.records):
            label = row["identity"]
            if row["domain"] != "known" or label not in self.ids or self.ids[label] in self.examples:
                continue
            display, _, _ = examples[index]
            model_input, _, _ = model_examples[index]
            self.examples[self.ids[label]] = (encode(tensor_image(display)), model_input)
            if len(self.examples) == 8:
                break

    def prepare(self, source):
        return prepare_face(source, self.image_size)

    def reference(self, index):
        if not 0 <= index < len(self.labels):
            raise HTTPException(404, "Development reference not found.")
        return {"row": index, "id": self.ids[int(self.labels[index])], "image": f"/api/gallery/{index}"}

    def example(self, example_id):
        try:
            return self.examples[example_id]
        except KeyError as exc:
            raise HTTPException(404, "Development example not found.") from exc

    def search(self, tensor):
        with self.lock:
            started = perf_counter()
            ranked = rank_candidates(self.model, tensor, self.vectors, self.labels)
            latency = (perf_counter() - started) * 1000
        candidates = [{**self.reference(row), "score": score} for row, _, score in ranked]
        return {"candidates": candidates, "cutoff": self.cutoff,
                "above_cutoff": candidates[0]["score"] >= self.cutoff, "latency_ms": latency}

    def explain(self, tensor, row):
        reference = self.reference(row)
        with self.lock:
            cam = cosine_cam(self.model, tensor, self.vectors[row])
            with torch.inference_mode():
                score = float(np.clip(self.model(tensor.unsqueeze(0)).numpy()[0] @ self.vectors[row], -1, 1))
        mask = Image.fromarray(np.uint8(cam * 255)).resize((144, 144), Image.Resampling.BILINEAR)
        a = np.asarray(mask, dtype=np.float32) / 255
        heatmap = Image.fromarray(np.uint8(np.stack((26 + 229*a, 24 + 135*a, 69 - 24*a), axis=-1)))
        original = tensor_image(tensor).resize((144, 144), Image.Resampling.BICUBIC)
        blend = Image.composite(heatmap, original, mask.point(lambda v: int(v * .72)))
        return {"reference": reference, "score": score, "original": inline(original),
                "heatmap": inline(heatmap), "overlay": inline(blend), "has_signal": bool(cam.max() > 0)}


class Settings(BaseModel):
    brightness: float = Field(1, ge=.25, le=1)
    blur: Literal[1, 3, 5, 7, 9, 11] = 1
    jpeg: int = Field(100, ge=15, le=100)
    occlusion: float = Field(0, ge=0, le=.65)


@asynccontextmanager
async def lifespan(application):
    application.state.prototype = None
    application.state.evidence = None
    application.state.cases = None
    try:
        demo = demo_enabled()
        application.state.cases = Workspace(workspace_root(demo=demo), demo=demo)
    except (OSError, ValueError, SQLAlchemyError):
        LOGGER.exception("The private local case workspace could not be opened")
    try:
        application.state.evidence = load_evidence(ROOT)
    except (OSError, ValueError, TypeError, KeyError):
        LOGGER.exception("Saved evidence could not be loaded")
    try:
        torch.set_num_threads(4)
        application.state.prototype = Prototype()
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        LOGGER.exception("The FindKin development bundle could not be activated")
    workspace = application.state.cases
    stop = asyncio.Event()
    task = None
    if workspace is not None:
        workspace.monitor_interval = interval_seconds()
        workspace.monitor_error = False
        task = asyncio.create_task(run_monitor(workspace, stop))
        workspace.monitor_task = task
    try:
        yield
    finally:
        if task is not None:
            stop.set()
            try:
                await task
            finally:
                workspace.close()


app = FastAPI(title="FindKin local research API", lifespan=lifespan)
app.include_router(case_router)
app.include_router(quality_router)


@app.middleware("http")
async def local_only(request, call_next):
    if request.url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        return Response(status_code=403)
    origin = request.headers.get("origin")
    authority = request.headers.get("host")
    if origin and origin not in {f"http://{authority}", "http://localhost:5173", "http://127.0.0.1:5173"}:
        return Response(status_code=403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-store"
    return response


def prototype(request):
    engine = request.app.state.prototype
    if engine is None:
        raise HTTPException(503, "The verified model bundle is unavailable. Check the local startup log.")
    return engine


async def upload_tensor(request, engine):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Use a JPEG or PNG file no larger than 8 MiB.")
        body.extend(chunk)
    if not body:
        raise HTTPException(422, "Choose an image first.")
    return await run_in_threadpool(lambda: engine.prepare(decode(body)))


@app.get("/api/health")
def health(request: Request):
    engine = request.app.state.prototype
    return {"ready": engine is not None, "evidence_ready": request.app.state.evidence is not None,
            "runtime": "Local CPU", "model": "Spatial Triplet CNN"}


@app.get("/api/model")
def model_info(request: Request):
    engine = prototype(request)
    return {"name": "Spatial Triplet CNN", "checkpoint": CHECKPOINT_SHA256, "seed": 42,
            "epoch": 24, "input": 64, "embedding": 128, "spatial_bins": 2,
            "parameters": sum(p.numel() for p in engine.model.parameters()),
            "cutoff": engine.cutoff, "reference_images": len(engine.labels),
            "reference_identities": len(engine.ids), "training_images": 2219, "training_identities": 260}


@app.get("/api/evidence")
def evidence(request: Request):
    if request.app.state.evidence is None:
        raise HTTPException(503, "Saved experiment evidence is unavailable.")
    return request.app.state.evidence


@app.get("/api/gallery")
def gallery(request: Request):
    engine = prototype(request)
    return {"references": [engine.reference(i) for i in range(len(engine.labels))],
            "examples": [{"id": key, "image": f"/api/examples/{key}"} for key in engine.examples],
            "role": "Original LFW validation gallery"}


@app.get("/api/gallery/{row}")
def thumbnail(row: int, request: Request):
    engine = prototype(request)
    engine.reference(row)
    return Response(engine.thumbnails[row], media_type="image/png")


@app.get("/api/examples/{example_id}")
def example_image(example_id: str, request: Request):
    return Response(prototype(request).example(example_id)[0], media_type="image/png")


@app.post("/api/inference")
async def inference(request: Request):
    engine = prototype(request)
    return await run_in_threadpool(engine.search, await upload_tensor(request, engine))


@app.post("/api/examples/{example_id}/inference")
def example_inference(example_id: str, request: Request):
    engine = prototype(request)
    return engine.search(engine.example(example_id)[1])


@app.post("/api/explain/{row}")
async def explain(row: int, request: Request):
    engine = prototype(request)
    engine.reference(row)
    return await run_in_threadpool(engine.explain, await upload_tensor(request, engine), row)


@app.post("/api/examples/{example_id}/explain/{row}")
def example_explain(example_id: str, row: int, request: Request):
    engine = prototype(request)
    return engine.explain(engine.example(example_id)[1], row)


@app.post("/api/robustness/{example_id}")
def robustness(example_id: str, settings: Settings, request: Request):
    engine = prototype(request)
    clean = engine.example(example_id)[1]
    altered = clean.unsqueeze(0) * settings.brightness
    if settings.blur > 1:
        altered = corruption(altered, "blur", settings.blur)
    if settings.jpeg < 100:
        altered = corruption(altered, "jpeg", (95 - settings.jpeg) / 40)
    if settings.occlusion:
        altered = corruption(altered, "occlusion", settings.occlusion / .15)
    return {"clean": engine.search(clean), "altered": engine.search(altered[0]),
            "preview": inline(tensor_image(altered[0])), "expected": example_id}


if (DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def index():
    if not (DIST / "index.html").is_file():
        return Response("Frontend build missing. Run scripts/start-findkin.ps1.", status_code=503)
    return FileResponse(DIST / "index.html", headers={
        "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; "
                                   "style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
    })
