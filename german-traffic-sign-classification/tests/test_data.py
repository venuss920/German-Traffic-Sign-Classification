import numpy as np
import pytest

from traffic_sign_classification.data_loader import validate_split


def test_validate_split_accepts_valid_data():
    images = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    labels = np.array([0, 1, 2, 3])
    validate_split(images, labels)


def test_validate_split_rejects_mismatched_counts():
    images = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    labels = np.array([0, 1, 2])
    with pytest.raises(ValueError, match="does not match"):
        validate_split(images, labels)


def test_validate_split_rejects_wrong_image_shape():
    images = np.zeros((4, 28, 28, 3), dtype=np.uint8)
    labels = np.array([0, 1, 2, 3])
    with pytest.raises(ValueError, match="expected image shape"):
        validate_split(images, labels)
