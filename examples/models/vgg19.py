from pathlib import Path

from fashion_mnist import load_fashion_mnist
from nn.neuroshift import *

MODEL_PATH = "vgg19.keras"


def train_vgg19(train_images, train_labels) -> Network:
    network = (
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
