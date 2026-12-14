from pathlib import Path

import numpy as np

from fashion_mnist import load_fashion_mnist
from nn.neuroshift import (
    Conv,
    DepthwiseSeparableConv,
    GlobalAveragePooling,
    FullyConnected
)
from nn import Network


def train(train_images, train_labels) -> Network:
    network = (
            Conv(32, (3, 3))
            >> DepthwiseSeparableConv(64)
            >> DepthwiseSeparableConv(128, stride=2)
            >> DepthwiseSeparableConv(128)
            >> DepthwiseSeparableConv(256, stride=2)
            >> DepthwiseSeparableConv(256)
            >> GlobalAveragePooling()
            >> FullyConnected(10)
            >> Network()
            << Network.TrainingConfig(epochs=5, batch_size=32)
            << (train_images, train_labels)
            >> "mobilenet.keras"
    )

    network.model.summary()
    return network


def main():
    (train_images, train_labels), (
        test_images, test_labels
    ) = load_fashion_mnist()

    if not Path("mobilenet.keras").exists():
        network = train(train_images, train_labels)
    else:
        network = Network() << "mobilenet.keras"

    image = test_images[0:20]
    prediction = np.argmax(network(image), axis=1)
    print("Predictions:", prediction)
    print("Labels:", test_labels[0:20])





if __name__ == "__main__":
    main()
