"""Model inference over a loader and metric computation."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)


@torch.no_grad()
def evaluate_model(model, test_loader, device):
    """Run the model over ``test_loader``.

    Returns ``(preds, labels, probs)`` as numpy arrays.
    """
    model.eval()
    all_preds: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    for inputs, labels in test_loader:
        outputs = model(inputs.to(device))
        probs = F.softmax(outputs, dim=1)
        all_preds.append(probs.argmax(dim=1).cpu().numpy())
        all_labels.append(labels.cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels))
        all_probs.append(probs.cpu().numpy())

    if not all_preds:
        return np.array([], dtype=int), np.array([], dtype=int), np.zeros((0, 0))
    return np.concatenate(all_preds), np.concatenate(all_labels), np.concatenate(all_probs)


def calculate_metrics(y_true: Sequence[int], y_pred: Sequence[int], y_prob, classes: Sequence[str]) -> Dict[str, Any]:
    """Compute accuracy, per-class report, confusion matrix and one-vs-rest ROC curves.

    Note the argument order follows scikit-learn: ground truth first, then predictions.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)
    labels = list(range(len(classes)))

    clf_report = classification_report(
        y_true, y_pred, labels=labels, target_names=list(classes), output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fpr: Dict[str, np.ndarray] = {}
    tpr: Dict[str, np.ndarray] = {}
    roc_auc: Dict[str, float] = {}
    for i, class_name in enumerate(classes):
        positives = y_true == i
        if positives.all() or not positives.any():
            # ROC is undefined when a class is absent (or the only one present) in y_true.
            fpr[class_name], tpr[class_name], roc_auc[class_name] = np.array([]), np.array([]), float("nan")
            continue
        fpr[class_name], tpr[class_name], _ = roc_curve(positives, y_prob[:, i])
        roc_auc[class_name] = float(auc(fpr[class_name], tpr[class_name]))

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            macro_auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=labels))
    except ValueError:
        macro_auc = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "macro_roc_auc": macro_auc,
        "classification_report": clf_report,
        "confusion_matrix": cm,
        "fpr": fpr,
        "tpr": tpr,
        "roc_auc": roc_auc,
    }


def _clean(value: float):
    value = float(value)
    return None if np.isnan(value) else round(value, 6)


def metrics_to_json(metrics: Dict[str, Any], classes: Sequence[str]) -> Dict[str, Any]:
    """Compact, JSON-serialisable summary (suitable for `dvc metrics show`)."""
    report = metrics["classification_report"]
    per_class = {
        name: {
            "precision": _clean(report[name]["precision"]),
            "recall": _clean(report[name]["recall"]),
            "f1": _clean(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
            "roc_auc": _clean(metrics["roc_auc"][name]),
        }
        for name in classes
    }
    return {
        "accuracy": _clean(metrics["accuracy"]),
        "macro_f1": _clean(metrics["macro_f1"]),
        "weighted_f1": _clean(metrics["weighted_f1"]),
        "macro_roc_auc": _clean(metrics["macro_roc_auc"]),
        "num_samples": int(np.asarray(metrics["confusion_matrix"]).sum()),
        "per_class": per_class,
        "confusion_matrix": np.asarray(metrics["confusion_matrix"]).tolist(),
    }
