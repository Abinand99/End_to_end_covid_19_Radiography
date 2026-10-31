"""Plots for training curves and evaluation results.

Every function saves to ``save_path`` (if given) and closes the figure, so they are
safe to call from scripts and headless servers. Pass ``show=True`` in a notebook.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def _finish(fig, save_path: Optional[str], show: bool) -> None:
    fig.tight_layout()
    if save_path:
        directory = os.path.dirname(save_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_training_history(history: dict, save_path: Optional[str] = None, show: bool = False) -> None:
    """Plot loss and accuracy curves from the ``history`` dict returned by ``train_model``."""
    epochs = history.get("epoch") or list(range(1, len(history["train_loss"]) + 1))
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 5))

    ax_loss.plot(epochs, history["train_loss"], marker="o", label="Training loss")
    ax_loss.plot(epochs, history["val_loss"], marker="o", label="Validation loss")
    ax_loss.set_title("Training and Validation Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend()

    if history.get("train_acc"):
        ax_acc.plot(epochs, history["train_acc"], marker="o", label="Training accuracy")
    ax_acc.plot(epochs, history["val_acc"], marker="o", label="Validation accuracy")
    if history.get("best_epoch"):
        ax_acc.axvline(history["best_epoch"], color="grey", linestyle="--", label="Best epoch")
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.legend()

    _finish(fig, save_path, show)


def plot_confusion_matrix(cm, classes: Sequence[str], save_path: Optional[str] = None, show: bool = False) -> None:
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    _finish(fig, save_path, show)


def plot_roc_curves(fpr, tpr, roc_auc, classes: Sequence[str], save_path: Optional[str] = None, show: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    for class_name in classes:
        if len(fpr[class_name]) == 0:
            continue
        ax.plot(fpr[class_name], tpr[class_name], label=f"{class_name} (AUC = {roc_auc[class_name]:.3f})")

    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (one-vs-rest)")
    ax.legend(loc="lower right")
    _finish(fig, save_path, show)
