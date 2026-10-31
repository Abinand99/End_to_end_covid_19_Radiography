"""End-to-end: prepare -> train -> evaluate -> predict, through the CLI."""

import io
import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

from src.deployment.predict import Predictor, load_model, predict_image
from src.main import main
from tests.conftest import CLASSES


def test_pipeline_outputs(trained_pipeline):
    config = trained_pipeline["config"]
    processed = Path(config["data"]["processed_dir"])
    models_dir = Path(config["paths"]["model_dir"])
    eval_dir = Path(config["paths"]["eval_dir"])

    for name in ("train.csv", "val.csv", "test.csv"):
        assert (processed / name).exists()
    for name in ("best_model.pth", "history.csv", "train_metrics.json", "training_history.png"):
        assert (models_dir / name).exists(), name
    for name in ("metrics.json", "classification_report.txt", "confusion_matrix.png", "roc_curves.png"):
        assert (eval_dir / name).exists(), name

    history = pd.read_csv(models_dir / "history.csv")
    assert list(history.columns) == ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"]
    assert len(history) == config["training"]["num_epochs"]

    metrics = json.loads((eval_dir / "metrics.json").read_text())
    assert set(metrics["per_class"]) == set(CLASSES)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["num_samples"] == len(pd.read_csv(processed / "test.csv"))

    checkpoint = torch.load(models_dir / "best_model.pth", weights_only=True)
    assert checkpoint["classes"] == CLASSES
    assert checkpoint["epoch"] >= 1


def test_predict_cli_json(trained_pipeline, capsys):
    config = trained_pipeline["config"]
    image = pd.read_csv(Path(config["data"]["processed_dir"]) / "test.csv")["image_path"].iloc[0]
    capsys.readouterr()
    assert main(["predict", image, "--json", "--config", str(trained_pipeline["config_path"])]) == 0
    results = json.loads(capsys.readouterr().out)
    assert results[0]["image"] == image
    assert results[0]["label"] in CLASSES


def test_predictor_inputs(trained_pipeline):
    config = trained_pipeline["config"]
    predictor = Predictor(config["paths"]["best_model"], device="cpu")
    image_path = pd.read_csv(Path(config["data"]["processed_dir"]) / "test.csv")["image_path"].iloc[0]

    from_path = predictor.predict(image_path)
    assert from_path["label"] in CLASSES
    assert sum(from_path["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert from_path["confidence"] == pytest.approx(max(from_path["probabilities"].values()))

    raw = Path(image_path).read_bytes()
    assert predictor.predict(raw)["label"] == from_path["label"]
    assert predictor.predict(Image.open(io.BytesIO(raw)))["label"] == from_path["label"]
    assert len(predictor.predict_batch([image_path, raw])) == 2

    model, classes = load_model(config["paths"]["best_model"])
    label, confidence = predict_image(image_path, model, predictor.transform, classes, "cpu")
    assert label == from_path["label"]
    assert confidence == pytest.approx(from_path["confidence"], abs=1e-5)
