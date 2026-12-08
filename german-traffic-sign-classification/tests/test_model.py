import pytest

tf = pytest.importorskip("tensorflow")

from traffic_sign_classification.model import build_cnn_model


def test_model_output_shape():
    model = build_cnn_model()
    assert model.output_shape == (None, 43)


def test_model_is_compiled():
    model = build_cnn_model()
    assert model.optimizer is not None
    assert model.loss == "categorical_crossentropy"
