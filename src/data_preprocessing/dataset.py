"""Dataset discovery, splitting and the PyTorch ``Dataset`` for chest X-rays."""

from __future__ import annotations

import os
from collections import Counter
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
SPLIT_NAMES = ("train", "val", "test")


class X_RayDataset(Dataset):
    """Chest X-ray dataset backed by a dataframe with ``image_path`` and ``label`` columns.

    Labels are encoded with a fixed ``classes`` order so that every split (and the
    deployed model) agrees on which index means which class.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        transform=None,
        is_train: bool = True,
        classes: Optional[Sequence[str]] = None,
    ):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform
        self.is_train = is_train

        # Default to sorted label names (what sklearn's LabelEncoder would produce).
        self.classes = list(classes) if classes is not None else sorted(self.dataframe["label"].unique())
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}

        unknown = set(self.dataframe["label"]) - set(self.class_to_idx)
        if unknown:
            raise ValueError(f"Labels {sorted(unknown)} are not in classes {self.classes}")
        self.labels = self.dataframe["label"].map(self.class_to_idx).to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, idx: int):
        img_path = self.dataframe.iloc[idx]["image_path"]
        label = int(self.labels[idx])
        with Image.open(img_path) as img:
            image = img.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

    def get_class_weights(self) -> Dict[int, float]:
        """Inverse-frequency ("balanced") weight per class index."""
        class_counts = Counter(self.labels.tolist())
        total_samples = len(self.labels)
        n_present = len(class_counts)
        return {
            idx: (total_samples / (n_present * class_counts[idx])) if class_counts.get(idx) else 1.0
            for idx in range(len(self.classes))
        }

    def get_class_weights_tensor(self) -> torch.Tensor:
        weights = self.get_class_weights()
        return torch.tensor([weights[i] for i in range(len(self.classes))], dtype=torch.float32)


def load_data(base_path: str, classes: Sequence[str], image_subdir: Optional[str] = "images") -> pd.DataFrame:
    """Collect ``(image_path, label)`` rows from ``<base_path>/<class>/<image_subdir>/``."""
    if not os.path.isdir(base_path):
        raise FileNotFoundError(
            f"Dataset directory '{base_path}' does not exist. "
            "Fetch the data with `dvc pull` or point data.base_path at your copy of the dataset."
        )

    data = {"image_path": [], "label": []}
    for class_name in classes:
        class_path = os.path.join(base_path, class_name, image_subdir or "")
        if not os.path.isdir(class_path):
            raise FileNotFoundError(f"Class directory not found: {class_path}")
        # Sorting makes the split reproducible across machines/filesystems.
        for img_name in sorted(os.listdir(class_path)):
            if img_name.lower().endswith(IMAGE_EXTENSIONS):
                data["image_path"].append(os.path.join(class_path, img_name))
                data["label"].append(class_name)

    df = pd.DataFrame(data=data)
    if df.empty:
        raise ValueError(f"No images found under '{base_path}' for classes {list(classes)}")
    return df


def split_data(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
    stratify_col: str = "label",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/val/test split. ``val_size`` and ``test_size`` are fractions of ``df``."""
    holdout = val_size + test_size
    train_df, temp_df = train_test_split(
        df,
        test_size=holdout,
        stratify=df[stratify_col],
        random_state=random_state,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_size / holdout,
        stratify=temp_df[stratify_col],
        random_state=random_state,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def split_paths(processed_dir: str) -> Dict[str, str]:
    return {name: os.path.join(processed_dir, f"{name}.csv") for name in SPLIT_NAMES}


def prepare_splits(config: dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Scan the raw dataset, split it and write ``train/val/test.csv`` to ``data.processed_dir``."""
    data_cfg = config["data"]
    df = load_data(data_cfg["base_path"], data_cfg["classes"], data_cfg.get("image_subdir", "images"))
    train_df, val_df, test_df = split_data(
        df,
        val_size=data_cfg["val_size"],
        test_size=data_cfg["test_size"],
        random_state=data_cfg.get("random_state", 42),
    )

    processed_dir = data_cfg.get("processed_dir", "data/processed")
    os.makedirs(processed_dir, exist_ok=True)
    paths = split_paths(processed_dir)
    for name, split_df in zip(SPLIT_NAMES, (train_df, val_df, test_df)):
        split_df.to_csv(paths[name], index=False)

    print(f"Found {len(df)} images in {data_cfg['base_path']}")
    print(df["label"].value_counts().to_string())
    print(f"Split -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)} (saved to {processed_dir})")
    return train_df, val_df, test_df


def load_splits(config: dict, create_if_missing: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the processed split CSVs, creating them from the raw data if needed."""
    paths = split_paths(config["data"].get("processed_dir", "data/processed"))
    if not all(os.path.exists(p) for p in paths.values()):
        if not create_if_missing:
            missing = [p for p in paths.values() if not os.path.exists(p)]
            raise FileNotFoundError(f"Missing split files {missing}. Run `python prepare_data.py` first.")
        return prepare_splits(config)
    return tuple(pd.read_csv(paths[name]) for name in SPLIT_NAMES)
