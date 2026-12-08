"""Independent evaluation of a saved traffic sign CNN."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from traffic_sign_classification.data_loader import load_dataset
from traffic_sign_classification.preprocessing import preprocess_dataset
from traffic_sign_classification.visualization import load_class_names


def evaluate_model(
    model_path: str | Path,
    data_dir: str | Path,
    output_dir: str | Path,
) -> dict:
    """Evaluate a saved Keras model using the held-out test split."""
    _, _, (x_test, y_test) = load_dataset(data_dir)
    x_test = preprocess_dataset(x_test)

    model = tf.keras.models.load_model(model_path)
    probabilities = model.predict(x_test, verbose=1)
    predicted_labels = np.argmax(probabilities, axis=1)

    loss, accuracy = model.evaluate(
        x_test,
        tf.keras.utils.to_categorical(y_test, num_classes=43),
        verbose=0,
    )

    class_names = load_class_names(Path(data_dir) / "signnames.csv")
    target_names = [
        class_names.get(class_id, f"Class {class_id}")
        for class_id in range(43)
    ]

    report_text = classification_report(
        y_test,
        predicted_labels,
        labels=list(range(43)),
        target_names=target_names,
        zero_division=0,
    )
    report_dict = classification_report(
        y_test,
        predicted_labels,
        labels=list(range(43)),
        target_names=target_names,
        zero_division=0,
        output_dict=True,
    )
    matrix = confusion_matrix(y_test, predicted_labels, labels=list(range(43)))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "classification_report.txt").write_text(
        report_text, encoding="utf-8"
    )
    pd.DataFrame(matrix).to_csv(
        output_dir / "confusion_matrix.csv", index=False
    )

    metrics = {
        "test_loss": float(loss),
        "test_accuracy": float(accuracy),
        "num_test_samples": int(len(y_test)),
        "classification_report": report_dict,
    }
    with (output_dir / "evaluation_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    fig, ax = plt.subplots(figsize=(13, 11))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.set_title("Confusion matrix - German traffic sign classification")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_xticks(range(43))
    ax.set_yticks(range(43))
    ax.tick_params(axis="x", labelrotation=90)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=250)
    plt.close(fig)

    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"\n{report_text}")
    print(f"Evaluation artifacts saved to: {output_dir}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained German traffic sign CNN."
    )
    parser.add_argument(
        "--model-path", default="outputs/models/traffic_sign_cnn.keras"
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs/metrics")
    args = parser.parse_args()

    evaluate_model(args.model_path, args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
