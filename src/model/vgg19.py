from pathlib import Path

from fashion_mnist import load_fashion_mnist
from neuroshift import *

MODEL_PATH = "vgg19.keras"


def train(train_images, train_labels, model_path, epochs=5, batch_size=32) -> Network:
    return (
        # Block 1
            ConvLayer(16, (3, 3))
            >> ConvLayer(16, (3, 3))
            >> MaxPoolingLayer()

            # Block 2
            >> ConvLayer(32, (3, 3))
            >> ConvLayer(32, (3, 3))
            >> MaxPoolingLayer()

            # Block 3
            >> ConvLayer(64, (3, 3))
            >> ConvLayer(64, (3, 3))
            >> ConvLayer(64, (3, 3))
            >> ConvLayer(64, (3, 3))
            >> MaxPoolingLayer()

            # Block 4
            >> ConvLayer(128, (3, 3))
            >> ConvLayer(128, (3, 3))
            >> ConvLayer(128, (3, 3))
            >> ConvLayer(128, (3, 3))
            >> MaxPoolingLayer(padding="same")

            # Block 5
            >> ConvLayer(128, (3, 3))
            >> ConvLayer(128, (3, 3))
            >> ConvLayer(128, (3, 3))
            >> ConvLayer(128, (3, 3))

            # Classification
            >> FlattenLayer()
            >> FCLayer(256, activation="relu")
            >> DropoutLayer(0.5)
            >> FCLayer(128, activation="relu")
            >> DropoutLayer(0.5)
            >> FCLayer(10)

            >> Network()
            << Network.TrainingConfig(epochs=epochs, batch_size=batch_size)
            << (train_images, train_labels)
            >> model_path
    )
