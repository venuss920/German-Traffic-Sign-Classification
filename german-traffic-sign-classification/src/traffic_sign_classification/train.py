"""End-to-end CNN training pipeline."""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from traffic_sign_classification.data_loader import load_dataset
from traffic_sign_classification.model import build_cnn_model
from traffic_sign_classification.preprocessing import (
    encode_labels,
    preprocess_dataset,
)
from traffic_sign_classification.visualization import plot_training_history


def train(args: argparse.Namespace) -> dict:
    """Load data, preprocess it, train the CNN, and save artifacts."""
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_dataset(
        args.data_dir
    )

    print("Dataset shapes:")
    print(f"  Training:   images={x_train.shape}, labels={y_train.shape}")
    print(f"  Validation: images={x_val.shape}, labels={y_val.shape}")
    print(f"  Testing:    images={x_test.shape}, labels={y_test.shape}")

    x_train = preprocess_dataset(x_train)
    x_val = preprocess_dataset(x_val)
    x_test = preprocess_dataset(x_test)

    y_train_encoded = encode_labels(y_train)
    y_val_encoded = encode_labels(y_val)
    y_test_encoded = encode_labels(y_test)

    model = build_cnn_model(learning_rate=args.learning_rate)
    model.summary()

    output_dir = Path(args.output_dir)
    model_dir = output_dir / "models"
    figure_dir = output_dir / "figures"
    metrics_dir = output_dir / "metrics"

    for directory in (model_dir, figure_dir, metrics_dir):
        directory.mkdir(parents=True, exist_ok=True)

    history = model.fit(
        x_train,
        y_train_encoded,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(x_val, y_val_encoded),
        verbose=1,
        shuffle=True,
    )

    test_loss, test_accuracy = model.evaluate(
        x_test, y_test_encoded, verbose=1
    )

    model_path = model_dir / "traffic_sign_cnn.keras"
    model.save(model_path)

    plot_training_history(
        history, figure_dir / "training_history.png"
    )

    results = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.learning_rate),
        "random_seed": int(args.seed),
        "num_classes": 43,
        "train_samples": int(len(y_train)),
        "validation_samples": int(len(y_val)),
        "test_samples": int(len(y_test)),
    }

    with (metrics_dir / "training_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nTest loss:     {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Saved model:   {model_path}")

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the German traffic sign CNN."
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
