import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src.deployment.app import create_app
from tests.conftest import CLASSES


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.full((48, 48), 120, dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_api_with_model(trained_pipeline):
    app = create_app(
        model_path=trained_pipeline["config"]["paths"]["best_model"],
        config_path=str(trained_pipeline["config_path"]),
        device="cpu",
    )
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["model_loaded"] is True and health["status"] == "ok"

        assert client.get("/classes").json() == {"classes": CLASSES}

        response = client.post("/predict", files={"file": ("xray.png", _png_bytes(), "image/png")})
        assert response.status_code == 200
        body = response.json()
        assert body["filename"] == "xray.png"
        assert body["label"] in CLASSES
        assert set(body["probabilities"]) == set(CLASSES)
        assert "disclaimer" in body

        bad = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
        assert bad.status_code == 400

        empty = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
        assert empty.status_code == 400

        page = client.get("/")
        assert page.status_code == 200 and "<form" in page.text


def test_api_without_model(tmp_path):
    app = create_app(model_path=str(tmp_path / "missing.pth"), device="cpu")
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["model_loaded"] is False
        assert "Checkpoint not found" in health["error"]

        response = client.post("/predict", files={"file": ("xray.png", _png_bytes(), "image/png")})
        assert response.status_code == 503
