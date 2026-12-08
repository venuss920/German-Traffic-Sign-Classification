"""Image and label preprocessing functions."""

import cv2
import numpy as np


NUM_CLASSES = 43


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """
    Convert an RGB traffic sign image to normalized grayscale.

    The GTSRB pickle dataset is expected to contain RGB images.
    """
    if image.shape != (32, 32, 3):
        raise ValueError(f"Expected image shape (32, 32, 3), got {image.shape}")

    grayscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    equalized = cv2.equalizeHist(grayscale)
    normalized = equalized.astype(np.float32) / 255.0

    return normalized


def preprocess_dataset(images: np.ndarray) -> np.ndarray:
    """Preprocess an image batch and add the channel dimension."""
    processed = np.stack([preprocess_image(image) for image in images])
    return processed[..., np.newaxis].astype(np.float32)


def encode_labels(labels: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Convert integer class IDs to one-hot encoded vectors."""
    labels = np.asarray(labels)

    if labels.ndim != 1:
        raise ValueError("Labels must be a one-dimensional array.")

    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError(f"Labels must be in the range 0 to {num_classes - 1}.")

    return np.eye(num_classes, dtype=np.float32)[labels.astype(np.int64)]
