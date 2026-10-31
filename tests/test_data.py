import pandas as pd
import pytest
import torch

from src.data_preprocessing.dataset import X_RayDataset, load_data, load_splits, prepare_splits, split_data
from src.data_preprocessing.preprocessing import build_eval_transform, get_transforms
from tests.conftest import CLASSES, IMAGES_PER_CLASS


def test_load_data_collects_only_images(raw_dir):
    df = load_data(str(raw_dir), CLASSES)
    assert len(df) == len(CLASSES) * IMAGES_PER_CLASS
    assert df["label"].value_counts().to_dict() == {c: IMAGES_PER_CLASS for c in CLASSES}
    assert not df["image_path"].str.endswith(".txt").any()
    assert not df["image_path"].str.contains("masks").any()


def test_load_data_is_deterministic(raw_dir):
    pd.testing.assert_frame_equal(load_data(str(raw_dir), CLASSES), load_data(str(raw_dir), CLASSES))


def test_load_data_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="dvc pull"):
        load_data(str(tmp_path / "does-not-exist"), CLASSES)
    (tmp_path / "raw").mkdir()
    with pytest.raises(FileNotFoundError, match="Class directory"):
        load_data(str(tmp_path / "raw"), CLASSES)


def test_split_data_is_stratified_disjoint_and_reproducible(raw_dir):
    df = load_data(str(raw_dir), CLASSES)
    train_df, val_df, test_df = split_data(df, val_size=0.25, test_size=0.25, random_state=0)

    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    assert len(test_df) == pytest.approx(0.25 * len(df), abs=2)
    assert len(val_df) == pytest.approx(0.25 * len(df), abs=2)

    paths = [set(split["image_path"]) for split in (train_df, val_df, test_df)]
    assert not (paths[0] & paths[1]) and not (paths[0] & paths[2]) and not (paths[1] & paths[2])
    for split in (train_df, val_df, test_df):
        assert set(split["label"]) == set(CLASSES)

    again = split_data(df, val_size=0.25, test_size=0.25, random_state=0)
    pd.testing.assert_frame_equal(test_df, again[2])


def test_dataset_items_and_fixed_label_mapping(raw_dir):
    df = load_data(str(raw_dir), CLASSES)
    subset = df[df["label"] == "Normal"]  # a split that only contains one class
    dataset = X_RayDataset(subset, transform=build_eval_transform({"resize": [64, 64]}), classes=CLASSES)

    image, label = dataset[0]
    assert isinstance(image, torch.Tensor) and image.shape == (3, 64, 64)
    assert label == CLASSES.index("Normal")
    assert len(dataset) == IMAGES_PER_CLASS


def test_dataset_default_classes_match_label_encoder_order(raw_dir):
    df = load_data(str(raw_dir), CLASSES)
    assert X_RayDataset(df).classes == sorted(CLASSES)


def test_dataset_rejects_unknown_labels(raw_dir):
    df = load_data(str(raw_dir), CLASSES)
    with pytest.raises(ValueError, match="not in classes"):
        X_RayDataset(df, classes=["COVID", "Normal"])


def test_class_weights_are_inverse_frequency(raw_dir):
    df = load_data(str(raw_dir), CLASSES)
    imbalanced = pd.concat([df, df[df["label"] == "COVID"]])  # COVID twice as frequent
    weights = X_RayDataset(imbalanced, classes=CLASSES).get_class_weights()
    assert weights[0] == pytest.approx(len(imbalanced) / (4 * 2 * IMAGES_PER_CLASS))
    assert weights[1] == pytest.approx(len(imbalanced) / (4 * IMAGES_PER_CLASS))
    tensor = X_RayDataset(df, classes=CLASSES).get_class_weights_tensor()
    assert torch.allclose(tensor, torch.ones(len(CLASSES)))


def test_prepare_and_load_splits(test_config):
    train_df, val_df, test_df = prepare_splits(test_config)
    loaded = load_splits(test_config, create_if_missing=False)
    for original, reloaded in zip((train_df, val_df, test_df), loaded):
        pd.testing.assert_frame_equal(original, reloaded)


def test_load_splits_without_files_raises(test_config):
    with pytest.raises(FileNotFoundError, match="prepare_data.py"):
        load_splits(test_config, create_if_missing=False)


def test_train_transform_respects_config(test_config):
    from torchvision import transforms

    train_tf, val_tf = get_transforms(test_config)
    flips = [t for t in train_tf.transforms if isinstance(t, transforms.RandomHorizontalFlip)]
    assert len(flips) == 1 and flips[0].p == 0.5  # used to be p=True, i.e. always flipped

    test_config["transforms"]["train"]["random_horizontal_flip"] = True
    flips = [t for t in get_transforms(test_config)[0].transforms if isinstance(t, transforms.RandomHorizontalFlip)]
    assert flips[0].p == 0.5

    test_config["transforms"]["train"]["random_horizontal_flip"] = False
    assert not any(isinstance(t, transforms.RandomHorizontalFlip) for t in get_transforms(test_config)[0].transforms)
    assert not any(isinstance(t, transforms.RandomRotation) for t in val_tf.transforms)
