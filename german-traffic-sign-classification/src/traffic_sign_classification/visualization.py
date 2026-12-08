"""Exploratory data analysis and training visualization."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from traffic_sign_classification.data_loader import load_dataset


def load_class_names(csv_path: str | Path) -> dict[int, str]:
    """Load class names from signnames.csv."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Class-name file not found: {csv_path}")

    frame = pd.read_csv(csv_path)
    required = {"ClassId", "SignName"}
    if not required.issubset(frame.columns):
        raise ValueError(
            f"{csv_path} must contain columns: {', '.join(sorted(required))}"
        )

    return dict(zip(frame["ClassId"].astype(int), frame["SignName"].astype(str)))


def plot_class_samples(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: dict[int, str],
    output_path: str | Path,
    samples_per_class: int = 5,
    seed: int = 0,
) -> None:
    """Save a grid of randomly selected training images for each class."""
    rng = np.random.default_rng(seed)
    classes = sorted(np.unique(labels).tolist())

    fig, axes = plt.subplots(
        len(classes),
        samples_per_class,
        figsize=(samples_per_class * 2.2, len(classes) * 1.35),
        squeeze=False,
    )

    for row, class_id in enumerate(classes):
        class_images = images[labels == class_id]
        for col in range(samples_per_class):
            ax = axes[row, col]
            if len(class_images):
                image = class_images[rng.integers(0, len(class_images))]
                ax.imshow(image)
            ax.axis("off")
            if col == 0:
                ax.set_ylabel(
                    f"{class_id}: {class_names.get(class_id, 'Unknown')}",
                    rotation=0,
                    labelpad=115,
                    va="center",
                    fontsize=7,
                )

    fig.suptitle("Training samples by traffic sign class")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_class_distribution(
    labels: np.ndarray,
    class_names: dict[int, str],
    output_path: str | Path,
) -> None:
    """Save the number of training images per class."""
    class_ids, counts = np.unique(labels, return_counts=True)
    names = [class_names.get(int(class_id), str(class_id)) for class_id in class_ids]

    fig, ax = plt.subplots(figsize=(16, 6))
    ax.bar(class_ids, counts)
    ax.set_title("Training dataset class distribution")
    ax.set_xlabel("Traffic sign class ID")
    ax.set_ylabel("Number of images")
    ax.set_xticks(class_ids)
    ax.tick_params(axis="x", labelrotation=90)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_training_history(history, output_path: str | Path) -> None:
    """Save training and validation loss/accuracy curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(history.history["loss"], label="Training")
    axes[0].plot(history.history["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Categorical cross-entropy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(history.history["accuracy"], label="Training")
    axes[1].plot(history.history["val_accuracy"], label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dataset analysis figures.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs/figures")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    (x_train, y_train), _, _ = load_dataset(args.data_dir)
    class_names = load_class_names(Path(args.data_dir) / "signnames.csv")
    output_dir = Path(args.output_dir)

    plot_class_samples(
        x_train, y_train, class_names,
        output_dir / "class_samples.png",
        seed=args.seed,
    )
    plot_class_distribution(
        y_train, class_names, output_dir / "class_distribution.png"
    )
    print(f"Dataset figures saved to: {output_dir}")


if __name__ == "__main__":
    main()
