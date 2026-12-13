import numpy as np

from neuroshift import (
    Network,
    ConvLayer,
    DepthwiseSeparableConvLayer,
    GlobalAveragePoolingLayer,
    FCLayer
)

from fashion_mnist import load_fashion_mnist


if __name__ == "__main__":

    (train_images, train_labels), (
        test_images, test_labels
    ) = load_fashion_mnist()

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

    # Load the saved model
    network = Network() << "mobilenet.keras"

    # Evaluate predictions
    predictions = np.argmax(
        network(test_images, verbose=0), axis=1
    )

    accuracy = np.mean(predictions == test_labels)

    print(f"Test accuracy: {accuracy:.2%}")