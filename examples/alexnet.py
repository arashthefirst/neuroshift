from pathlib import Path

import numpy as np
from neuroshift import *
from fashion_mnist import load_fashion_mnist

MODEL_PATH = "alexnet.keras"


def train_alexnet(train_images, train_labels) -> Network:
    return (
        ConvLayer(32, (5, 5))
        >> MaxPoolingLayer()

        >> ConvLayer(64, (5, 5))
        >> MaxPoolingLayer()

        >> ConvLayer(128, (3, 3))
        >> ConvLayer(128, (3, 3))
        >> ConvLayer(64, (3, 3))
        >> MaxPoolingLayer()

        >> FlattenLayer()
        >> FCLayer(256, activation="relu")
        >> DropoutLayer(0.5)
        >> FCLayer(256, activation="relu")
        >> DropoutLayer(0.5)
        >> FCLayer(10)

        >> Network()
        << Network.TrainingConfig(epochs=10, batch_size=32)
        << (train_images, train_labels)
        >> MODEL_PATH
    )


def main():
    (train_images, train_labels), (
        test_images, test_labels
    ) = load_fashion_mnist()

    if not Path(MODEL_PATH).exists():
        network = train_alexnet(train_images, train_labels)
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