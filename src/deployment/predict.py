"""Inference helpers used by the CLI and the REST API."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from PIL import Image

from src.data_preprocessing.preprocessing import build_eval_transform
from src.models.checkpoint import load_model_from_checkpoint
from src.training.utils import get_device

ImageInput = Union[str, Path, bytes, Image.Image]


def _to_pil(image: ImageInput) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        with Image.open(io.BytesIO(image)) as img:
            return img.convert("RGB")
    with Image.open(image) as img:
        return img.convert("RGB")


class Predictor:
    """Loads a checkpoint once and classifies chest X-ray images."""

    def __init__(self, model_path: str, config: Optional[dict] = None, device: Optional[str] = None):
        self.device = torch.device(device) if device else get_device(config or {"device": "auto"})
        self.model, self.classes, transform_cfg = load_model_from_checkpoint(model_path, self.device, config)
        self.transform = build_eval_transform(transform_cfg)
        self.model_path = str(model_path)

    @torch.no_grad()
    def predict_batch(self, images: Sequence[ImageInput]) -> List[Dict]:
        if not images:
            return []
        batch = torch.stack([self.transform(_to_pil(img)) for img in images]).to(self.device)
        probabilities = F.softmax(self.model(batch), dim=1).cpu()

        results = []
        for probs in probabilities:
            idx = int(probs.argmax())
            results.append(
                {
                    "label": self.classes[idx],
                    "confidence": float(probs[idx]),
                    "probabilities": {name: float(p) for name, p in zip(self.classes, probs)},
                }
            )
        return results

    def predict(self, image: ImageInput) -> Dict:
        """Return ``{'label', 'confidence', 'probabilities'}`` for one image."""
        return self.predict_batch([image])[0]


def predict_image(image_path, model, transform, class_names, device):
    """Classify a single image with an already-loaded model. Returns ``(label, confidence)``."""
    model.eval()
    image = _to_pil(image_path)
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = F.softmax(model(tensor), dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    return class_names[predicted.item()], confidence.item()


def load_model(model_path: str, device="cpu", config: Optional[dict] = None):
    """Load a trained model in eval mode. Returns ``(model, class_names)``."""
    model, classes, _ = load_model_from_checkpoint(model_path, device=device, config=config)
    return model, classes
