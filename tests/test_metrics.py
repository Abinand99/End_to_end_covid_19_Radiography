import json
import math

import numpy as np
import pytest

from src.evaluation.metrics import calculate_metrics, metrics_to_json
from src.evaluation.visualization import plot_confusion_matrix, plot_roc_curves, plot_training_history

CLASSES = ["a", "b", "c"]


def _one_hot(labels, n=3, confidence=0.9):
    probs = np.full((len(labels), n), (1 - confidence) / (n - 1))
    probs[np.arange(len(labels)), labels] = confidence
    return probs


def test_perfect_predictions():
    y = np.array([0, 1, 2, 0, 1, 2])
    metrics = calculate_metrics(y, y, _one_hot(y), CLASSES)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert all(v == 1.0 for v in metrics["roc_auc"].values())
    assert np.array_equal(metrics["confusion_matrix"], np.diag([2, 2, 2]))


def test_argument_order_is_truth_then_prediction():
    y_true = np.array([0, 0, 0, 1])
    y_pred = np.array([0, 0, 0, 0])
    metrics = calculate_metrics(y_true, y_pred, _one_hot(y_pred), CLASSES)
    # Recall of class 0 is 1.0, precision 0.75 - swapping the arguments would flip these.
    assert metrics["classification_report"]["a"]["recall"] == 1.0
    assert metrics["classification_report"]["a"]["precision"] == 0.75


def test_missing_class_and_json_summary():
    y_true = np.array([0, 1, 0, 1])  # class "c" never appears
    y_pred = np.array([0, 1, 1, 1])
    metrics = calculate_metrics(y_true, y_pred, _one_hot(y_pred), CLASSES)
    assert math.isnan(metrics["roc_auc"]["c"])
    assert metrics["confusion_matrix"].shape == (3, 3)

    summary = metrics_to_json(metrics, CLASSES)
    json.dumps(summary)  # must be serialisable
    assert summary["per_class"]["c"]["roc_auc"] is None
    assert summary["accuracy"] == pytest.approx(0.75)
    assert summary["num_samples"] == 4


def test_plots_are_written(tmp_path):
    history = {
        "epoch": [1, 2],
        "train_loss": [1.0, 0.5],
        "train_acc": [0.5, 0.7],
        "val_loss": [1.1, 0.6],
        "val_acc": [0.4, 0.6],
        "best_epoch": 2,
    }
    plot_training_history(history, str(tmp_path / "history.png"))

    y = np.array([0, 1, 2, 0, 1, 2])
    metrics = calculate_metrics(y, y, _one_hot(y), CLASSES)
    plot_confusion_matrix(metrics["confusion_matrix"], CLASSES, str(tmp_path / "sub" / "cm.png"))
    plot_roc_curves(metrics["fpr"], metrics["tpr"], metrics["roc_auc"], CLASSES, str(tmp_path / "roc.png"))

    for name in ("history.png", "sub/cm.png", "roc.png"):
        assert (tmp_path / name).stat().st_size > 0
