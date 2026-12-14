from pathlib import Path

from fashion_mnist import load_fashion_mnist
from nn.neuroshift import *

MODEL_PATH = "vgg19.keras"


def train_vgg19(train_images, train_labels) -> Network:
    network = (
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
            << Network.TrainingConfig(epochs=5, batch_size=32)
            << (train_images, train_labels)
            >> MODEL_PATH
    )

    return network


def main():
    (train_images, train_labels), (
        test_images, test_labels
    ) = load_fashion_mnist()

    if not Path(MODEL_PATH).exists():
        network = train_vgg19(train_images, train_labels)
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
