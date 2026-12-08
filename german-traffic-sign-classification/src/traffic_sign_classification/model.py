"""Original sequential CNN architecture for 43-class traffic sign recognition."""

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling2D,
)


def build_cnn_model(
    input_shape: tuple[int, int, int] = (32, 32, 1),
    num_classes: int = 43,
    learning_rate: float = 0.001,
) -> tf.keras.Model:
    """
    Build and compile the CNN.

    The convolutional filters, kernel sizes, dropout rates, dense layer,
    and optimizer settings preserve the supplied original implementation.
    """
    model = Sequential(
        [
            Input(shape=input_shape),

            # First convolutional block
            Conv2D(filters=60, kernel_size=(5, 5), activation="relu"),
            Conv2D(filters=60, kernel_size=(3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),

            # Second convolutional block
            Conv2D(filters=50, kernel_size=(5, 5), activation="relu"),
            Conv2D(filters=50, kernel_size=(3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.5),

            # Classification head
            Flatten(),
            Dense(500, activation="relu"),
            Dropout(0.5),
            Dense(num_classes, activation="softmax"),
        ],
        name="german_traffic_sign_cnn",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model
