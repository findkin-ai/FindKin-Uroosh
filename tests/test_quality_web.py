"""Exercise the frozen image-quality integration without touching research splits."""
from io import BytesIO

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from findkin import quality_web


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(quality_web.router)
    return TestClient(app)


def test_assessment_uses_the_verified_frozen_r6(client):
    meta_response = client.get("/api/quality/model")
    assert meta_response.status_code == 200, meta_response.text
    meta = meta_response.json()
    assert (meta["size"], meta["seed"]) == (192, 42)
    assert meta["temperature"] > 0
    assert meta["classes"] == list(quality_web.LABELS)
    picture = BytesIO()
    Image.new("RGB", (80, 160), "forestgreen").save(picture, format="PNG")
    raw = picture.getvalue()
    response = client.post("/api/quality/assessment", content=raw)
    assert response.status_code == 200, response.text
    result = response.json()
    scores = {row["condition"]: row["value"] for row in result["probabilities"]}
    assert list(scores) == meta["classes"]
    assert sum(scores.values()) == pytest.approx(1)
    assert result["condition"] == max(scores, key=scores.get)
    assert result["confidence"] == scores[result["condition"]]
    assert result["latency_ms"] > 0


@pytest.mark.parametrize("body", [b"", b"not a photograph"])
def test_invalid_input(client, body):
    response = client.post("/api/quality/assessment", content=body)
    assert response.status_code == 422
    assert "detail" in response.json()


def test_upload_bound(client, monkeypatch):
    monkeypatch.setattr(quality_web, "MAX_UPLOAD_BYTES", 128)
    assert client.post("/api/quality/assessment", content=b"x" * 129).status_code == 413


def test_study_serves_saved_results_and_only_known_figures(client):
    response = client.get("/api/quality/study")
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["originals"] == 200
    assert data["fit_calibration_originals"] == 150
    assert set(data["regimes"]) == {"ordinary", "subtle", "strong"}
    assert len(data["runs"]) == 12
    assert all(run["history"] for run in data["runs"].values())
    assert data["summary"] and data["efficiency"] and data["ablations"] and data["targets"]
    assert client.get("/api/quality/gradcam/R6").headers["content-type"] == "image/png"
    assert client.get("/api/quality/gradcam/unknown").status_code == 404


def test_missing_bundle_fails_gracefully(client, monkeypatch, tmp_path):
    monkeypatch.setattr(quality_web, "PACKAGE", tmp_path)
    assert client.get("/api/quality/model").status_code == 503
    assert client.get("/api/quality/study").status_code == 503
