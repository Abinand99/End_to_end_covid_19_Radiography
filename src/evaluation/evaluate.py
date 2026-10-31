"""Evaluate a trained checkpoint on the held-out test split."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

from sklearn.metrics import classification_report

from src.data_preprocessing.dataset import X_RayDataset, load_splits
from src.data_preprocessing.preprocessing import build_eval_transform
from src.evaluation.metrics import calculate_metrics, evaluate_model, metrics_to_json
from src.evaluation.visualization import plot_confusion_matrix, plot_roc_curves
from src.models.checkpoint import load_model_from_checkpoint
from src.training.train import make_loader
from src.training.utils import get_device


def run_evaluation(config: dict, checkpoint_path: Optional[str] = None) -> Dict[str, Any]:
    """Evaluate on ``test.csv`` and write metrics + plots to ``paths.eval_dir``.

    Returns the JSON summary that is written to ``metrics.json``.
    """
    device = get_device(config)
    checkpoint_path = checkpoint_path or config["paths"]["best_model"]
    eval_dir = config["paths"].get("eval_dir", "evaluation")
    os.makedirs(eval_dir, exist_ok=True)

    model, classes, transform_cfg = load_model_from_checkpoint(checkpoint_path, device=device, config=config)
    print(f"Loaded {checkpoint_path} on {device}")

    _, _, test_df = load_splits(config, create_if_missing=False)
    test_dataset = X_RayDataset(test_df, transform=build_eval_transform(transform_cfg), is_train=False, classes=classes)
    test_loader = make_loader(
        test_dataset,
        config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"].get("num_workers", 4),
        device=device,
    )

    test_preds, test_labels, test_probs = evaluate_model(model, test_loader, device)
    metrics = calculate_metrics(test_labels, test_preds, test_probs, classes)

    report = classification_report(
        test_labels, test_preds, labels=list(range(len(classes))), target_names=classes, digits=4, zero_division=0
    )
    print(f"Test samples: {len(test_dataset)}")
    print(f"Test Accuracy: {metrics['accuracy']:.4f}")
    print("\nClassification Report:")
    print(report)

    with open(os.path.join(eval_dir, "classification_report.txt"), "w") as f:
        f.write(report)
    plot_confusion_matrix(metrics["confusion_matrix"], classes, os.path.join(eval_dir, "confusion_matrix.png"))
    plot_roc_curves(
        metrics["fpr"], metrics["tpr"], metrics["roc_auc"], classes, os.path.join(eval_dir, "roc_curves.png")
    )

    summary = metrics_to_json(metrics, classes)
    with open(os.path.join(eval_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=4)
    print(f"Saved metrics and plots to {eval_dir}/")
    return summary
