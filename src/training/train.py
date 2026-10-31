"""Training loop and the end-to-end training entry point."""

from __future__ import annotations

import csv
import json
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data_preprocessing.dataset import X_RayDataset, load_splits
from src.data_preprocessing.preprocessing import get_transforms
from src.models.checkpoint import save_checkpoint
from src.models.model import build_model
from src.training.utils import get_device, set_seed

History = Dict[str, List[float]]


def train_one_epoch(model, loader, criterion, optimizer, device, desc: str = "Training") -> Tuple[float, float]:
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, labels in tqdm(loader, desc=desc, unit="batch", leave=False, dynamic_ncols=True):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def validate(model, loader, criterion, device, desc: str = "Validation") -> Tuple[float, float]:
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, labels in tqdm(loader, desc=desc, unit="batch", leave=False, dynamic_ncols=True):
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        running_loss += criterion(outputs, labels).item() * inputs.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / max(total, 1), correct / max(total, 1)


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    device,
    num_epochs: int = 25,
    patience: int = 5,
    checkpoint_path: Optional[str] = None,
    config: Optional[dict] = None,
):
    """Train with early stopping on validation accuracy.

    The best weights (by validation accuracy) are restored before returning and, if
    ``checkpoint_path`` and ``config`` are given, saved there whenever they improve.

    Returns ``(model, history)`` where ``history`` holds per-epoch metrics.
    """
    model = model.to(device)
    history: History = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}

    best_val_acc = -1.0
    best_epoch = 0
    # Deep copy: state_dict() returns references that keep changing during training.
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    epochs_without_improvement = 0

    for epoch in range(1, num_epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, desc=f"Epoch {epoch}/{num_epochs} train"
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device, desc=f"Epoch {epoch}/{num_epochs} val")
        scheduler.step(val_loss)

        for key, value in zip(history, (epoch, train_loss, train_acc, val_loss, val_acc, lr)):
            history[key].append(value)

        message = (
            f"Epoch {epoch}/{num_epochs} => Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, LR: {lr:.2e}"
        )
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
            if checkpoint_path and config is not None:
                save_checkpoint(checkpoint_path, model, config, epoch=epoch, val_acc=val_acc, val_loss=val_loss)
                message += "  <- new best model saved"
            else:
                message += "  <- new best"
        else:
            epochs_without_improvement += 1
        tqdm.write(message)

        if patience and epochs_without_improvement >= patience:
            tqdm.write(f"Early stopping at epoch {epoch}: no improvement for {patience} epochs.")
            break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_val_acc"] = best_val_acc
    return model, history


def setup_training(
    model,
    class_weights,
    device,
    learning_rate: float,
    weight_decay: float,
    scheduler_factor: float = 0.5,
    scheduler_patience: int = 3,
):
    """Return ``(criterion, optimizer, scheduler)``."""
    weight = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weight)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=learning_rate, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=scheduler_factor, patience=scheduler_patience)
    return criterion, optimizer, scheduler


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int, device: torch.device) -> DataLoader:
    if device.type == "cpu":
        num_workers = 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


def save_history(history: dict, model_dir: str) -> None:
    os.makedirs(model_dir, exist_ok=True)
    per_epoch = [key for key, value in history.items() if isinstance(value, list)]
    with open(os.path.join(model_dir, "history.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(per_epoch)
        writer.writerows(zip(*(history[key] for key in per_epoch)))

    summary = {
        "best_epoch": history["best_epoch"],
        "best_val_acc": history["best_val_acc"],
        "epochs_trained": len(history["epoch"]),
        "final_train_loss": history["train_loss"][-1] if history["train_loss"] else None,
        "final_val_loss": history["val_loss"][-1] if history["val_loss"] else None,
    }
    with open(os.path.join(model_dir, "train_metrics.json"), "w") as f:
        json.dump(summary, f, indent=4)


def run_training(config: dict):
    """Full training run driven by the config. Returns ``(model, history)``."""
    from src.evaluation.visualization import plot_training_history

    set_seed(config.get("seed", 42))
    device = get_device(config)
    print(f"Using device: {device}")

    classes = config["data"]["classes"]
    train_df, val_df, _ = load_splits(config)
    train_transform, val_transform = get_transforms(config)
    train_dataset = X_RayDataset(train_df, transform=train_transform, is_train=True, classes=classes)
    val_dataset = X_RayDataset(val_df, transform=val_transform, is_train=False, classes=classes)
    print(f"Train samples: {len(train_dataset)}, validation samples: {len(val_dataset)}")

    train_cfg = config["training"]
    num_workers = train_cfg.get("num_workers", 4)
    train_loader = make_loader(train_dataset, train_cfg["batch_size"], True, num_workers, device)
    val_loader = make_loader(val_dataset, train_cfg["batch_size"], False, num_workers, device)

    model = build_model(config).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Model: {config['model'].get('name', 'efficientnet_b0')} ({n_trainable:,}/{n_total:,} trainable params)")

    scheduler_cfg = train_cfg.get("lr_scheduler", {})
    criterion, optimizer, scheduler = setup_training(
        model,
        train_dataset.get_class_weights_tensor(),
        device,
        train_cfg["learning_rate"],
        train_cfg["weight_decay"],
        scheduler_factor=scheduler_cfg.get("factor", 0.5),
        scheduler_patience=scheduler_cfg.get("patience", 3),
    )

    paths = config["paths"]
    model, history = train_model(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler,
        device,
        num_epochs=train_cfg["num_epochs"],
        patience=train_cfg.get("early_stopping_patience", 5),
        checkpoint_path=paths["best_model"],
        config=config,
    )

    model_dir = paths.get("model_dir", "models")
    save_history(history, model_dir)
    plot_training_history(history, os.path.join(model_dir, "training_history.png"))
    print(
        f"Best validation accuracy {history['best_val_acc']:.4f} at epoch {history['best_epoch']}. "
        f"Checkpoint: {paths['best_model']}"
    )
    return model, history
