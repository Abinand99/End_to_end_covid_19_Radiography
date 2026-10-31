"""REST API for chest X-ray classification.

Run locally::

    uvicorn src.deployment.app:app --host 0.0.0.0 --port 8000

Environment variables:
    MODEL_PATH   checkpoint to serve (default: ``paths.best_model`` from the config)
    CONFIG_PATH  config file (default: ``configs/config.yaml``)
    DEVICE       force a device, e.g. ``cpu`` or ``cuda``
"""

from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from typing import Dict, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from src.deployment.predict import Predictor
from src.utils.config import load_config

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
DISCLAIMER = "Research/educational use only. Not a medical device and not a substitute for a radiologist."


class Prediction(BaseModel):
    filename: Optional[str] = None
    label: str
    confidence: float
    probabilities: Dict[str, float]
    disclaimer: str = DISCLAIMER


def _default_model_path(config: Optional[dict]) -> str:
    if config is not None:
        return config["paths"]["best_model"]
    return "models/best_model.pth"


def create_app(
    model_path: Optional[str] = None,
    config_path: Optional[str] = None,
    device: Optional[str] = None,
) -> FastAPI:
    state: Dict[str, object] = {"predictor": None, "error": None}

    def load_predictor() -> None:
        try:
            config = load_config(config_path)
        except FileNotFoundError:
            config = None
        path = model_path or os.environ.get("MODEL_PATH") or _default_model_path(config)
        try:
            state["predictor"] = Predictor(path, config=config, device=device or os.environ.get("DEVICE"))
            state["error"] = None
        except Exception as exc:  # keep the server up so /health can report the problem
            state["predictor"] = None
            state["error"] = f"{type(exc).__name__}: {exc}"

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        load_predictor()
        yield

    app = FastAPI(
        title="COVID-19 Radiography Classifier",
        description="Classifies chest X-rays as COVID, Lung_Opacity, Normal or Viral Pneumonia. " + DISCLAIMER,
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.model_state = state

    def get_predictor() -> Predictor:
        predictor = state["predictor"]
        if predictor is None:
            raise HTTPException(status_code=503, detail=f"Model not loaded: {state['error']}")
        return predictor  # type: ignore[return-value]

    @app.get("/health")
    def health():
        predictor = state["predictor"]
        return {
            "status": "ok" if predictor is not None else "model_not_loaded",
            "model_loaded": predictor is not None,
            "model_path": getattr(predictor, "model_path", None),
            "device": str(getattr(predictor, "device", "")) or None,
            "error": state["error"],
        }

    @app.get("/classes")
    def classes():
        return {"classes": get_predictor().classes}

    @app.post("/predict", response_model=Prediction)
    async def predict(file: UploadFile = File(...)):
        predictor = get_predictor()
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Empty file.")
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File too large (max 10 MB).")
        try:
            with Image.open(io.BytesIO(contents)) as img:
                image = img.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc

        result = predictor.predict(image)
        return Prediction(filename=file.filename, **result)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return INDEX_HTML

    return app


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>X-ray Classifier</title>
<style>
  :root { --bg:#f7f7f8; --fg:#1d1d1f; --muted:#6b6b70; --card:#fff; --accent:#2563eb; --bar:#dbe4ff; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#141416; --fg:#ececf0; --muted:#9a9aa2; --card:#1f1f23; --accent:#6c9bff; --bar:#2b3555; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font:16px/1.5 system-ui, sans-serif; }
  main { max-width:640px; margin:0 auto; padding:32px 16px; }
  .card { background:var(--card); border-radius:12px; padding:24px; box-shadow:0 1px 3px rgba(0,0,0,.08); }
  h1 { font-size:1.5rem; margin:0 0 4px; }
  p.muted { color:var(--muted); margin:0 0 20px; font-size:.9rem; }
  input[type=file] { width:100%; margin-bottom:16px; }
  button { background:var(--accent); color:#fff; border:0; border-radius:8px; padding:10px 18px; font-size:1rem; cursor:pointer; }
  button:disabled { opacity:.5; cursor:default; }
  img { max-width:100%; border-radius:8px; margin-top:16px; display:none; }
  .row { margin:8px 0; }
  .bar { height:8px; border-radius:4px; background:var(--bar); overflow:hidden; }
  .bar > span { display:block; height:100%; background:var(--accent); }
  .label { display:flex; justify-content:space-between; font-size:.9rem; }
  #result h2 { font-size:1.2rem; margin:20px 0 8px; }
  .error { color:#d33; }
</style>
</head>
<body>
<main>
  <div class="card">
    <h1>Chest X-ray Classifier</h1>
    <p class="muted">Upload a chest radiograph to classify it as COVID, Lung Opacity, Normal or Viral Pneumonia.
      Research/educational use only: not a diagnostic tool.</p>
    <form id="form">
      <input id="file" type="file" accept="image/*" required>
      <button id="submit" type="submit">Classify</button>
    </form>
    <img id="preview" alt="Uploaded X-ray preview">
    <div id="result"></div>
  </div>
</main>
<script>
const form = document.getElementById('form');
const fileInput = document.getElementById('file');
const preview = document.getElementById('preview');
const result = document.getElementById('result');
const submit = document.getElementById('submit');

fileInput.addEventListener('change', () => {
  const file = fileInput.files[0];
  if (file) { preview.src = URL.createObjectURL(file); preview.style.display = 'block'; }
  result.innerHTML = '';
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;
  submit.disabled = true;
  result.textContent = 'Classifying...';
  const body = new FormData();
  body.append('file', file);
  try {
    const response = await fetch('predict', { method: 'POST', body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || response.statusText);
    const rows = Object.entries(data.probabilities)
      .sort((a, b) => b[1] - a[1])
      .map(([name, p]) => `<div class="row"><div class="label"><span>${name}</span><span>${(p * 100).toFixed(1)}%</span></div>
        <div class="bar"><span style="width:${(p * 100).toFixed(1)}%"></span></div></div>`)
      .join('');
    result.innerHTML = `<h2>${data.label} (${(data.confidence * 100).toFixed(1)}%)</h2>${rows}`;
  } catch (err) {
    result.innerHTML = '';
    const message = document.createElement('p');
    message.className = 'error';
    message.textContent = 'Error: ' + err.message;
    result.appendChild(message);
  } finally {
    submit.disabled = false;
  }
});
</script>
</body>
</html>
"""


app = create_app()
