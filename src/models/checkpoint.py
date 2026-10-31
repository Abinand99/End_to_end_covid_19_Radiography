"""Saving and loading self-describing model checkpoints."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import torch

from src.models.model import EfficientNetCOVID


def save_checkpoint(path: str, model: torch.nn.Module, config: dict, **extra: Any) -> None:
    """Save weights together with everything needed to rebuild the model for inference."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    checkpoint = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "classes": list(config["data"]["classes"]),
        "model_config": dict(config["model"]),
        "transform_config": dict(config["transforms"]["val"]),
        **extra,
    }
    torch.save(checkpoint, path)


def load_checkpoint(path: str, map_location="cpu") -> Dict[str, Any]:
    """Load a checkpoint. Plain ``state_dict`` files (older format) are wrapped transparently."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}. Train a model first (`python train.py`).")
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    if "model_state_dict" not in checkpoint:
        checkpoint = {"model_state_dict": checkpoint}
    return checkpoint


def load_model_from_checkpoint(
    path: str,
    device="cpu",
    config: Optional[dict] = None,
) -> Tuple[EfficientNetCOVID, List[str], Dict[str, Any]]:
    """Rebuild the model from a checkpoint.

    Returns ``(model, classes, transform_config)``. ``config`` is only needed for
    plain state_dict checkpoints that don't carry their own metadata.
    """
    checkpoint = load_checkpoint(path, map_location=device)

    classes = checkpoint.get("classes") or (config or {}).get("data", {}).get("classes")
    model_cfg = checkpoint.get("model_config") or (config or {}).get("model")
    transform_cfg = checkpoint.get("transform_config") or (config or {}).get("transforms", {}).get("val", {})
    if not classes or model_cfg is None:
        raise ValueError(f"Checkpoint {path} has no metadata; pass the training config to load it.")

    model = EfficientNetCOVID(
        num_classes=len(classes),
        pretrained=False,  # weights come from the checkpoint
        unfreeze_layers=model_cfg.get("unfreeze_layers", 5),
        model_name=model_cfg.get("name", "efficientnet_b0"),
        dropout=model_cfg.get("dropout", 0.3),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, list(classes), transform_cfg
