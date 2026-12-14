from pathlib import Path

from nn.neuroshift import *


def train_vgg16(train_images, train_labels) -> Network:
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
            >> MaxPooling()

            # Block 4
            >> Conv(128, (3, 3))
            >> Conv(128, (3, 3))
            >> Conv(128, (3, 3))
            >> MaxPooling()

            # Block 5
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
            >> "vgg16.keras"

    )
    return network


def load_fashion_mnist():
    (x_train, y_train), (x_test, y_test) = (
        tf.keras.datasets.fashion_mnist.load_data()
    )

    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0

    x_train = x_train[..., np.newaxis]
    x_test = x_test[..., np.newaxis]

    return (x_train, y_train), (x_test, y_test)


def main():
    (train_images, train_labels), (
        test_images, test_labels
    ) = load_fashion_mnist()

    if not Path("vgg16.keras").exists():
        network = train_vgg16(train_images, train_labels)
    else:
        network = Network() << "vgg16.keras"

    image = test_images[0:20]
    prediction = np.argmax(network(image), axis=1)
    print("Predictions:", prediction)
    print("Labels:", test_labels[0:20])


if __name__ == "__main__":
    main()
