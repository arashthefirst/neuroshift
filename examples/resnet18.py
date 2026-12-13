from pathlib import Path

import numpy as np

from neuroshift import *
from fashion_mnist import load_fashion_mnist

MODEL_PATH = "resnet18.keras"


def train_resnet18(train_images, train_labels) -> Network:
    return (
        # Initial convolution
        ConvLayer(32, (3, 3))

        # Stage 1
        >> ResidualLayer(32)
        >> ResidualLayer(32)

        # Stage 2
        >> ResidualLayer(64, stride=2)
        >> ResidualLayer(64)

        # Stage 3
        >> ResidualLayer(128, stride=2)
        >> ResidualLayer(128)

        # Stage 4
        >> ResidualLayer(256, stride=2)
        >> ResidualLayer(256)

        # Classification
        >> GlobalAveragePoolingLayer()
        >> FCLayer(10)

        >> Network()
        << Network.TrainingConfig(epochs=5, batch_size=32)
        << (train_images, train_labels)
        >> MODEL_PATH
    )


def main():
    (train_images, train_labels), (
        test_images, test_labels
    ) = load_fashion_mnist()

    if not Path(MODEL_PATH).exists():
        network = train_resnet18(train_images, train_labels)
    else:
        network = Network() << MODEL_PATH

    predictions = np.argmax(
        network(test_images, verbose=0), axis=1
    )

    print("Predictions:", predictions[:20])
    print("Labels:     ", test_labels[:20])
    print(f"Accuracy: {np.mean(predictions == test_labels):.2%}")

    network.model.summary()


if __name__ == "__main__":
    main()