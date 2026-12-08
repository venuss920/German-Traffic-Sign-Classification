"""Loading and validation utilities for the GTSRB pickle dataset."""

from pathlib import Path
import pickle
from typing import Dict, Tuple

import numpy as np


def load_pickle(path: Path) -> Dict:
    """Load one pickle file."""
    with path.open("rb") as file:
        return pickle.load(file, encoding="latin1")


def load_dataset(data_dir: str | Path):
    """
    Load train, validation, and test splits.

    Returns:
        ((x_train, y_train), (x_val, y_val), (x_test, y_test))
    """
    data_dir = Path(data_dir)
    required_files = ("train.p", "valid.p", "test.p")

    missing = [name for name in required_files if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing dataset files in '{data_dir}': {', '.join(missing)}"
        )

    train = load_pickle(data_dir / "train.p")
    validation = load_pickle(data_dir / "valid.p")
    test = load_pickle(data_dir / "test.p")

    splits = (
        (np.asarray(train["features"]), np.asarray(train["labels"])),
        (np.asarray(validation["features"]), np.asarray(validation["labels"])),
        (np.asarray(test["features"]), np.asarray(test["labels"])),
    )

    for split_name, (images, labels) in zip(
        ("training", "validation", "testing"), splits
    ):
        validate_split(images, labels, split_name)

    return splits


def validate_split(
    images: np.ndarray,
    labels: np.ndarray,
    split_name: str = "dataset",
) -> None:
    """Validate image-label alignment and expected image dimensions."""
    if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
        raise ValueError(
            f"{split_name}: expected image shape (N, 32, 32, 3), "
            f"received {images.shape}"
        )

    if labels.ndim != 1:
        raise ValueError(
            f"{split_name}: expected one-dimensional labels, received {labels.shape}"
        )

    if len(images) != len(labels):
        raise ValueError(
            f"{split_name}: image count ({len(images)}) does not match "
            f"label count ({len(labels)})"
        )

    if len(images) == 0:
        raise ValueError(f"{split_name}: dataset split is empty")

    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError(f"{split_name}: labels must be integers")

    if np.any(labels < 0) or np.any(labels >= 43):
        raise ValueError(f"{split_name}: labels must be in the range 0 to 42")
