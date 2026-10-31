"""Shared fixtures: a tiny synthetic dataset laid out like the Kaggle COVID-19 Radiography Database."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from src.utils.config import load_config

os.environ.setdefault("MPLBACKEND", "Agg")

CLASSES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
IMAGES_PER_CLASS = 12
IMAGE_SIZE = 48


def make_fake_dataset(root: Path, classes=CLASSES, images_per_class: int = IMAGES_PER_CLASS) -> Path:
    """Create ``root/<class>/images/*.png`` grayscale images (plus masks/ and a stray file)."""
    rng = np.random.default_rng(0)
    for class_idx, class_name in enumerate(classes):
        image_dir = root / class_name / "images"
        mask_dir = root / class_name / "masks"
        image_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)
        for i in range(images_per_class):
            # Class-dependent brightness so the model has something to learn.
            mean = 40 + class_idx * 55
            pixels = np.clip(rng.normal(mean, 15, (IMAGE_SIZE, IMAGE_SIZE)), 0, 255).astype(np.uint8)
            Image.fromarray(pixels).save(image_dir / f"{class_name}-{i + 1}.png")
            Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(mask_dir / f"{class_name}-{i + 1}.png")
    (root / classes[0] / "images" / "README.txt").write_text("not an image")
    return root


def make_test_config(workdir: Path, raw_dir: Path) -> dict:
    config = load_config()
    config["data"].update(base_path=str(raw_dir), processed_dir=str(workdir / "processed"))
    config["paths"] = {
        "model_dir": str(workdir / "models"),
        "best_model": str(workdir / "models" / "best_model.pth"),
        "eval_dir": str(workdir / "evaluation"),
    }
    config["model"]["pretrained"] = False  # no network access needed
    config["training"].update(num_epochs=2, batch_size=8, num_workers=0, early_stopping_patience=5)
    config["transforms"]["train"]["resize"] = [64, 64]
    config["transforms"]["val"]["resize"] = [64, 64]
    config["device"] = "cpu"
    return config


def write_config(config: dict, path: Path) -> Path:
    with open(path, "w") as f:
        yaml.safe_dump(config, f)
    return path


@pytest.fixture
def raw_dir(tmp_path) -> Path:
    return make_fake_dataset(tmp_path / "raw")


@pytest.fixture
def test_config(tmp_path, raw_dir) -> dict:
    return make_test_config(tmp_path, raw_dir)


@pytest.fixture(scope="session")
def trained_pipeline(tmp_path_factory):
    """Run ``prepare + train + evaluate`` once through the CLI and share the outputs."""
    from src.main import main

    workdir = tmp_path_factory.mktemp("pipeline")
    raw = make_fake_dataset(workdir / "raw")
    config = make_test_config(workdir, raw)
    config_path = write_config(config, workdir / "config.yaml")

    assert main(["all", "--config", str(config_path)]) == 0
    return {"config": config, "config_path": config_path, "workdir": workdir}
