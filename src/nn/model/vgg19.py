from pathlib import Path

from nn.neuroshift import *

MODEL_PATH = "vgg19.keras"


def train(train_images, train_labels, model_path, epochs=5, batch_size=32, num_classes=10) -> Network:
    return (
        # Block 1
            Conv(16, (3, 3))
            >> Conv(16, (3, 3))
            >> MaxPooling()

            # Block 2
            >> Conv(32, (3, 3))
            >> Conv(32, (3, 3))
            >> MaxPooling()

            # Block 3
            >> Conv(64, (3, 3))
            >> Conv(64, (3, 3))
            >> Conv(64, (3, 3))
            >> Conv(64, (3, 3))
            >> MaxPooling()

            # Block 4
            >> Conv(128, (3, 3))
            >> Conv(128, (3, 3))
            >> Conv(128, (3, 3))
            >> Conv(128, (3, 3))
            >> MaxPooling(padding="same")

            # Block 5
            >> Conv(128, (3, 3))
            >> Conv(128, (3, 3))
            >> Conv(128, (3, 3))
            >> Conv(128, (3, 3))

            # Classification
            >> Flatten()
            >> FullyConnected(256, activation="relu")
            >> Dropout(0.5)
            >> FullyConnected(128, activation="relu")
            >> Dropout(0.5)
            >> FullyConnected(10)

            >> Network()
            << Network.TrainingConfig(epochs=epochs, batch_size=batch_size)
            << (train_images, train_labels)
            >> model_path
    )
