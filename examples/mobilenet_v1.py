from pathlib import Path

import numpy as np

from fashion_mnist import load_fashion_mnist
from neuroshift import (
    ConvLayer,
    DepthwiseSeparableConvLayer,
    GlobalAveragePoolingLayer,
    FCLayer
)
from neuroshift import Network


def train(train_images, train_labels) -> Network:
    network = (
            ConvLayer(32, (3, 3))
            >> DepthwiseSeparableConvLayer(64)
            >> DepthwiseSeparableConvLayer(128, stride=2)
            >> DepthwiseSeparableConvLayer(128)
            >> DepthwiseSeparableConvLayer(256, stride=2)
            >> DepthwiseSeparableConvLayer(256)
            >> GlobalAveragePoolingLayer()
            >> FCLayer(10)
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
