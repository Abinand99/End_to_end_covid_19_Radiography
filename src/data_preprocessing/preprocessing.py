"""Image transforms built from the ``transforms`` section of the config."""

from __future__ import annotations

from typing import Optional

from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _flip_probability(value) -> float:
    # Accept either a probability or a boolean switch (True -> 0.5).
    if isinstance(value, bool):
        return 0.5 if value else 0.0
    return float(value or 0.0)


def _normalize(cfg: dict) -> transforms.Normalize:
    norm = cfg.get("normalize") or {}
    return transforms.Normalize(mean=norm.get("mean", IMAGENET_MEAN), std=norm.get("std", IMAGENET_STD))


def build_train_transform(cfg: dict) -> transforms.Compose:
    steps = [transforms.Resize(tuple(cfg["resize"]))]

    flip_p = _flip_probability(cfg.get("random_horizontal_flip", 0.0))
    if flip_p > 0:
        steps.append(transforms.RandomHorizontalFlip(p=flip_p))

    rotation = cfg.get("random_rotation", 0)
    if rotation:
        steps.append(transforms.RandomRotation(rotation))

    jitter = cfg.get("color_jitter")
    if jitter:
        steps.append(
            transforms.ColorJitter(
                brightness=jitter.get("brightness", 0),
                contrast=jitter.get("contrast", 0),
                saturation=jitter.get("saturation", 0),
            )
        )

    steps += [transforms.ToTensor(), _normalize(cfg)]
    return transforms.Compose(steps)


def build_eval_transform(cfg: Optional[dict] = None) -> transforms.Compose:
    """Deterministic transform used for validation, testing and inference."""
    cfg = cfg or {}
    return transforms.Compose(
        [
            transforms.Resize(tuple(cfg.get("resize", (224, 224)))),
            transforms.ToTensor(),
            _normalize(cfg),
        ]
    )


def get_transforms(config: dict):
    """Return ``(train_transform, val_transform)``."""
    return (
        build_train_transform(config["transforms"]["train"]),
        build_eval_transform(config["transforms"]["val"]),
    )
