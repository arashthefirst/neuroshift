import numpy as np
import tensorflow as tf

from nn.neuroshift import (
    Network,
    Conv,
    MaxPooling,
    Flatten,
    FullyConnected
)


def load_fashion_mnist():
    (x_train, y_train), (x_test, y_test) = (
        tf.keras.datasets.fashion_mnist.load_data()
    )

    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0

    x_train = x_train[..., np.newaxis]
    x_test = x_test[..., np.newaxis]

    return (x_train, y_train), (x_test, y_test)


if __name__ == "__main__":

    (train_images, train_labels), (
        test_images, test_labels
    ) = load_fashion_mnist()

    network = (
            Conv(32, (3, 3))
            >> MaxPooling()
            >> Conv(64, (3, 3))
            >> MaxPooling()
            >> Flatten()
            >> FullyConnected(128, activation="relu")
            >> FullyConnected(10)
            >> Network()
            << Network.TrainingConfig(epochs=5, batch_size=32)
            << (train_images, train_labels)
            >> "fashion_cnn.keras"
    )

    network.model.summary()

    # Load the saved model
    network = Network() << "fashion_cnn.keras"

    # Evaluate predictions
    predictions = np.argmax(
        network(test_images, verbose=0), axis=1
    )

    accuracy = np.mean(predictions == test_labels)

    print(f"Test accuracy: {accuracy:.2%}")