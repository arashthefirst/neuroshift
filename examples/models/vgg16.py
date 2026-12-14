from pathlib import Path

from nn.neuroshift import *


def train_vgg16(train_images, train_labels) -> Network:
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
            >> MaxPoolingLayer()

            # Block 4
            >> ConvLayer(128, (3, 3))
            >> ConvLayer(128, (3, 3))
            >> ConvLayer(128, (3, 3))
            >> MaxPoolingLayer()

            # Block 5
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
