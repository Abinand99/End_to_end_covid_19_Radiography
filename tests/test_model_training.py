import pytest
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.data_preprocessing.dataset import X_RayDataset, load_data
from src.data_preprocessing.preprocessing import build_eval_transform
from src.models.checkpoint import load_model_from_checkpoint, save_checkpoint
from src.models.model import EfficientNetCOVID, build_model
from src.training.train import setup_training, train_model
from tests.conftest import CLASSES


def _trainable(module):
    return [p.requires_grad for p in module.parameters()]


def test_forward_shape():
    model = EfficientNetCOVID(num_classes=4, pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 4)


def test_unfreeze_layers():
    head_only = EfficientNetCOVID(pretrained=False, unfreeze_layers=0)
    assert not any(_trainable(head_only.base_model.features))
    assert all(_trainable(head_only.base_model.classifier))

    full = EfficientNetCOVID(pretrained=False, unfreeze_layers=-1)
    assert all(_trainable(full.base_model))

    partial = EfficientNetCOVID(pretrained=False, unfreeze_layers=2)
    features = partial.base_model.features
    assert all(_trainable(features[-2:])) and not any(_trainable(features[:-2]))


def test_unsupported_model_name():
    with pytest.raises(ValueError):
        EfficientNetCOVID(pretrained=False, model_name="resnet50")


def test_build_model_from_config(test_config):
    test_config["model"]["unfreeze_layers"] = 3
    model = build_model(test_config)
    assert model.base_model.classifier[-1].out_features == len(CLASSES)


def test_setup_training_returns_criterion_optimizer_scheduler():
    model = EfficientNetCOVID(pretrained=False, unfreeze_layers=0)
    criterion, optimizer, scheduler = setup_training(model, torch.ones(4), torch.device("cpu"), 1e-3, 1e-4)
    assert isinstance(criterion, torch.nn.CrossEntropyLoss)
    assert isinstance(optimizer, torch.optim.Adam)
    assert isinstance(scheduler, ReduceLROnPlateau)
    n_opt = sum(p.numel() for group in optimizer.param_groups for p in group["params"])
    assert n_opt == sum(p.numel() for p in model.parameters() if p.requires_grad)


def _loaders(raw_dir):
    df = load_data(str(raw_dir), CLASSES)
    dataset = X_RayDataset(df, transform=build_eval_transform({"resize": [32, 32]}), classes=CLASSES)
    return DataLoader(dataset, batch_size=16, shuffle=True), DataLoader(dataset, batch_size=16)


def test_train_model_early_stopping_and_checkpoint(monkeypatch, test_config, tmp_path):
    import src.training.train as train_module

    val_accuracies = iter([0.5, 0.4, 0.45, 0.3, 0.9])
    monkeypatch.setattr(train_module, "train_one_epoch", lambda *args, **kwargs: (1.0, 0.5))
    monkeypatch.setattr(train_module, "validate", lambda *args, **kwargs: (1.0, next(val_accuracies)))

    model = EfficientNetCOVID(pretrained=False, unfreeze_layers=0)
    criterion, optimizer, scheduler = setup_training(model, None, torch.device("cpu"), 1e-3, 0.0)
    ckpt = tmp_path / "best.pth"
    model, history = train_model(
        model,
        None,
        None,
        criterion,
        optimizer,
        scheduler,
        torch.device("cpu"),
        num_epochs=10,
        patience=3,
        checkpoint_path=str(ckpt),
        config=test_config,
    )
    # Best at epoch 1, then 3 epochs without improvement -> stop before the 0.9 epoch.
    assert history["epoch"] == [1, 2, 3, 4]
    assert history["best_epoch"] == 1
    assert history["best_val_acc"] == 0.5
    assert ckpt.exists()
    assert torch.load(ckpt, weights_only=True)["epoch"] == 1


def test_best_weights_are_restored(raw_dir, test_config):
    torch.manual_seed(0)
    train_loader, val_loader = _loaders(raw_dir)
    model = EfficientNetCOVID(pretrained=False, unfreeze_layers=0)
    criterion, optimizer, scheduler = setup_training(model, None, torch.device("cpu"), 1e-2, 0.0)
    model, history = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler, torch.device("cpu"), num_epochs=3, patience=0
    )
    from src.training.train import validate

    _, acc = validate(model, val_loader, criterion, torch.device("cpu"))
    assert acc == pytest.approx(history["best_val_acc"])


def test_checkpoint_round_trip(test_config, tmp_path):
    model = build_model(test_config)
    model.eval()
    path = tmp_path / "model.pth"
    save_checkpoint(str(path), model, test_config, epoch=1)

    loaded, classes, transform_cfg = load_model_from_checkpoint(str(path))
    assert classes == CLASSES
    assert transform_cfg["resize"] == [64, 64]
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x))


def test_legacy_state_dict_checkpoint_needs_config(test_config, tmp_path):
    model = build_model(test_config)
    path = tmp_path / "legacy.pth"
    torch.save(model.state_dict(), path)

    with pytest.raises(ValueError, match="no metadata"):
        load_model_from_checkpoint(str(path))
    loaded, classes, _ = load_model_from_checkpoint(str(path), config=test_config)
    assert classes == CLASSES


def test_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        load_model_from_checkpoint(str(tmp_path / "nope.pth"))
