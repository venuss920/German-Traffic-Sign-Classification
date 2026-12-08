# German Traffic Sign Classification using CNN

A reproducible, modular implementation of a convolutional neural network (CNN) for
43-class German traffic sign classification using the German Traffic Sign Recognition
Benchmark (GTSRB) data distributed in pickle format.

The project retains the original experiment's core design:

- 32 × 32 RGB input images
- RGB-to-grayscale conversion
- Histogram equalization and intensity normalization
- One-hot encoded labels (43 classes)
- Two convolutional blocks with max pooling
- Dropout regularization
- A 500-unit dense layer and 43-class softmax output
- Adam optimizer, learning rate 0.001, batch size 400, 10 epochs

> **Reproducibility note:** this repository contains code, not the dataset. Download the
> dataset separately and place the pickle files in `data/`. The results are not asserted
> in advance: run the experiment to generate your own metrics.

## Repository structure

```text
german-traffic-sign-classification/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── pyproject.toml
├── data/
│   ├── README.md
│   └── .gitkeep
├── outputs/
│   ├── figures/
│   │   └── .gitkeep
│   ├── metrics/
│   │   └── .gitkeep
│   └── models/
│       └── .gitkeep
├── src/
│   └── traffic_sign_classification/
│       ├── __init__.py
│       ├── data_loader.py
│       ├── preprocessing.py
│       ├── visualization.py
│       ├── model.py
│       ├── train.py
│       └── evaluate.py
└── tests/
    ├── __init__.py
    ├── test_data.py
    ├── test_preprocessing.py
    └── test_model.py
```

## Dataset

The original example uses the `jadslim/german-traffic-signs` repository:

<https://bitbucket.org/jadslim/german-traffic-signs>

Expected local files:

```text
data/
├── train.p
├── valid.p
├── test.p
└── signnames.csv
```

The commonly distributed split contains 34,799 training images, 4,410 validation
images, and 12,630 test images. The loader does not hardcode these counts; it validates
the dimensions and matching image/label counts of the files actually supplied.

Do not commit the pickle dataset unless its license and redistribution terms permit it.

## Methodology

### 1. Data loading and validation

The three pickle files are loaded independently. The loader checks that each image split
has a corresponding label for every image and that images have shape `(32, 32, 3)`.

### 2. Exploratory data analysis

The visualization module can generate:

- A sample grid containing images from each class
- A training-set class distribution chart

Class names are read from `signnames.csv`.

### 3. Image preprocessing

Each image is processed as follows:

1. Convert RGB to grayscale.
2. Apply histogram equalization.
3. Convert pixel values to `float32`.
4. Normalize intensities to `[0, 1]`.
5. Add a single channel dimension, producing `(32, 32, 1)`.

The GTSRB pickle images are treated as RGB arrays. If your local dataset has been
converted to BGR before saving, adjust the conversion code accordingly.

### 4. CNN architecture

| Layer | Configuration |
|---|---|
| Input | 32 × 32 × 1 |
| Conv2D | 60 filters, 5 × 5, ReLU |
| Conv2D | 60 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Conv2D | 50 filters, 5 × 5, ReLU |
| Conv2D | 50 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Dropout | 0.5 |
| Flatten | — |
| Dense | 500 units, ReLU |
| Dropout | 0.5 |
| Output | 43 units, softmax |

All convolutional layers use the Keras default `padding="valid"`, matching the
original model.

### 5. Training configuration

| Parameter | Value |
|---|---:|
| Epochs | 15 |
| Batch size | 400 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Categorical cross-entropy |
| Metric | Accuracy |
| Random seed | 0 |
| Number of classes | 43 |

### 6. Evaluation

The test split is evaluated only after training. The evaluation pipeline reports:

- Test loss and accuracy
- Per-class precision, recall and F1-score
- Confusion matrix
- Predicted class labels

## Installation

Python 3.10–3.12 is recommended. TensorFlow availability depends on the operating
system and Python version; consult the TensorFlow installation documentation if
installation fails on your platform.

```bash
git clone https://github.com/<YOUR_USERNAME>/german-traffic-sign-classification.git
cd german-traffic-sign-classification

python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

Install the project and dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Run the project

### 1. Inspect the dataset and generate exploratory figures

```bash
python -m traffic_sign_classification.visualization --data-dir data --output-dir outputs/figures
```

### 2. Train the CNN

```bash
python -m traffic_sign_classification.train \
  --data-dir data \
  --output-dir outputs \
  --epochs 15 \
  --batch-size 400 \
  --seed 0
```

PowerShell users can also run the command on one line:

```powershell
python -m traffic_sign_classification.train --data-dir data --output-dir outputs --epochs 15 --batch-size 400 --seed 0
```

### 3. Evaluate the saved model

```bash
python -m traffic_sign_classification.evaluate \
  --data-dir data \
  --model-path outputs/models/traffic_sign_cnn.keras \
  --output-dir outputs/metrics
```

### 4. Run automated tests

```bash
pytest
```

## Generated artifacts

Training creates:

```text
outputs/
├── figures/
│   └── training_history.png
└── models/
    └── traffic_sign_cnn.keras
```

Evaluation creates:

```text
outputs/
└── metrics/
    ├── classification_report.txt
    ├── confusion_matrix.csv
    ├── confusion_matrix.png
    └── evaluation_metrics.json
```

The generated model and outputs are excluded from Git by default. Commit selected,
reasonably sized figures or metric summaries if you want to display them in the README.
Do not commit large model files or datasets without considering repository size and
redistribution rights.


## Problem statement

This is a multiclass classification task: the CNN predicts one of 43 German traffic
sign categories from an input image.

The initial experiment identified the following challenges:

1. **Overfitting risk:** training accuracy can be higher than validation accuracy,
   indicating that the model may be learning training-specific patterns.
2. **Limited data per class:** the dataset is relatively small for a 43-class task.
3. **Class imbalance:** the number of images is not uniform across traffic sign
   categories. The class-distribution plot generated by the project makes this
   imbalance visible.
4. **Multiclass complexity:** visually similar traffic signs must be distinguished
   across many output classes.

The implemented CNN uses dropout regularization and validation monitoring. Further
experimentation can investigate class weighting, data augmentation, learning-rate
scheduling, early stopping, and task-specific fine-tuning.

## Experimental results

The following values are the results supplied for the 15-epoch experiment. They are
reported as observed results, not automatically regenerated or guaranteed by the
repository.

### Training and validation

| Metric | Result |
|---|---:|
| Epochs | 15 |
| Training loss | 0.0894 |
| Training accuracy | 97.89% |
| Validation loss | 0.0658 |
| Validation accuracy | 98.14% |

### Test-set evaluation

| Metric | Result |
|---|---:|
| Test loss | 0.1771 |
| Test accuracy | 95.55% |

The test accuracy is lower than the validation accuracy by approximately 2.59
percentage points. This indicates a generalization gap between the validation and
held-out test splits. The supplied final training accuracy is slightly lower than the
validation accuracy; this can occur because dropout is active during training and
disabled during validation, and because training metrics are accumulated while model
weights are changing across batches.

### Interpretation

- The model achieved **97.89% training accuracy** and **98.14% validation accuracy**.
- The held-out test accuracy was **95.55%**, which is the more important estimate of
  performance on unseen data.
- The test loss of **0.1771** is higher than the final validation loss of **0.0658**.
- The class-distribution plot should be reviewed alongside per-class precision, recall,
  F1-score, and the confusion matrix. Overall accuracy alone can hide weak performance
  on underrepresented classes.

### Fine-tuning and task dependency

Fine-tuning is **task-dependent**. The appropriate strategy depends on the dataset size,
class distribution, image characteristics, available pretrained weights, and target
deployment requirements. The supplied original script trains a CNN from scratch; it
does not contain a pretrained backbone or a separate fine-tuning stage. Therefore, the
results above should be described as CNN training results, not as results from a
fine-tuned pretrained model.

Potential follow-up experiments include:

- Fine-tune a pretrained image-classification backbone on the 43 traffic sign classes.
- Compare training from scratch against transfer learning using the same data splits.
- Apply class weighting or balanced sampling to address class imbalance.
- Use controlled data augmentation to improve robustness.
- Select hyperparameters using validation data and keep the test set for final evaluation.

Any fine-tuning experiment should be reported separately with its backbone, pretrained
weights, frozen/unfrozen layers, learning rate, number of epochs, and test metrics.

## Reproducibility and limitations

- The random seed is set for NumPy and TensorFlow. Exact bit-for-bit reproducibility is
  not guaranteed across hardware, TensorFlow versions, or GPU kernels.
- The model uses the original fixed 32 × 32 input size and 43 output classes.
- Histogram equalization is applied independently to each grayscale image.
- No data augmentation or hyperparameter search is included because these were not
  present in the supplied experiment.
- The original code imported `ImageDataGenerator` but did not use it; it is therefore
  not included in the refactored implementation.
- The original script referred to fine-tuning, but did not implement transfer learning
  or a fine-tuning stage. This repository accurately describes the implemented CNN
  training procedure.

## License

The source code in this repository is released under the MIT License. This license does
not automatically cover the dataset or third-party assets. See `LICENSE` and the
dataset source for their respective terms.
