import numpy as np
import pytest

from traffic_sign_classification.preprocessing import (
    encode_labels,
    preprocess_dataset,
    preprocess_image,
)


def test_preprocess_image_shape_and_range():
    image = np.random.default_rng(0).integers(
        0, 256, size=(32, 32, 3), dtype=np.uint8
    )
    result = preprocess_image(image)

    assert result.shape == (32, 32)
    assert result.dtype == np.float32
    assert 0.0 <= result.min() <= result.max() <= 1.0


def test_preprocess_dataset_shape():
    images = np.zeros((5, 32, 32, 3), dtype=np.uint8)
    result = preprocess_dataset(images)

    assert result.shape == (5, 32, 32, 1)
    assert result.dtype == np.float32


def test_encode_labels():
    labels = np.array([0, 1, 42])
    encoded = encode_labels(labels)

    assert encoded.shape == (3, 43)
    np.testing.assert_array_equal(encoded.sum(axis=1), [1, 1, 1])


def test_encode_labels_rejects_invalid_class():
    with pytest.raises(ValueError):
        encode_labels(np.array([43]))
