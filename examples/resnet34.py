from pathlib import Path

import numpy as np

from neuroshift import *
from fashion_mnist import load_fashion_mnist

MODEL_PATH = "resnet34.keras"


def train_resnet34(train_images, train_labels) -> Network:
    return (
            ConvLayer(32, (3, 3))

            # Stage 1 — 3 blocks
            >> ResidualLayer(32)
            >> ResidualLayer(32)
            >> ResidualLayer(32)

            # Stage 2 — 4 blocks
            >> ResidualLayer(64, stride=2)
            >> ResidualLayer(64)
            >> ResidualLayer(64)
            >> ResidualLayer(64)

            # Stage 3 — 6 blocks
            >> ResidualLayer(128, stride=2)
            >> ResidualLayer(128)
            >> ResidualLayer(128)
            >> ResidualLayer(128)
            >> ResidualLayer(128)
            >> ResidualLayer(128)

            # Stage 4 — 3 blocks
            >> ResidualLayer(256, stride=2)
            >> ResidualLayer(256)
            >> ResidualLayer(256)

            >> GlobalAveragePoolingLayer()
            >> FCLayer(10)

            >> Network()
            << Network.TrainingConfig(epochs=5, batch_size=32)
            << (train_images, train_labels)
            >> "resnet34.keras"
    )


def main():
    (train_images, train_labels), (
        test_images, test_labels
    ) = load_fashion_mnist()

    if not Path(MODEL_PATH).exists():
        network = train_resnet34(train_images, train_labels)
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
