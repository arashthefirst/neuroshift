from pathlib import Path

from nn.neuroshift import *

MODEL_PATH = "resnet50.keras"


def train_resnet50(train_images, train_labels) -> Network:
    network = (
            Conv(32, (3, 3))

            # Stage 1 — 3 bottleneck blocks
            >> BottleneckResidual(32)
            >> BottleneckResidual(32)
            >> BottleneckResidual(32)

            # Stage 2 — 4 bottleneck blocks
            >> BottleneckResidual(64, stride=2)
            >> BottleneckResidual(64)
            >> BottleneckResidual(64)
            >> BottleneckResidual(64)

            # Stage 3 — 6 bottleneck blocks
            >> BottleneckResidual(128, stride=2)
            >> BottleneckResidual(128)
            >> BottleneckResidual(128)
            >> BottleneckResidual(128)
            >> BottleneckResidual(128)
            >> BottleneckResidual(128)

            # Stage 4 — 3 bottleneck blocks
            >> BottleneckResidual(256, stride=2)
            >> BottleneckResidual(256)
            >> BottleneckResidual(256)

            # Classification head
            >> GlobalAveragePooling()
            >> FullyConnected(10)

            >> Network()
            << Network.TrainingConfig(
            epochs=5,
            batch_size=32
        )
            << (train_images, train_labels)
            >> MODEL_PATH
    )

    return network


def main():
    (train_images, train_labels), (
        test_images, test_labels
    ) = tf.keras.datasets.fashion_mnist.load_data()

    train_images = (
        train_images.astype("float32") / 255.0
    )[..., np.newaxis]

    test_images = (
        test_images.astype("float32") / 255.0
    )[..., np.newaxis]

    if not Path(MODEL_PATH).exists():
        network = train_resnet50(
            train_images, train_labels
        )
    else:
        network = Network() << MODEL_PATH

    predictions = np.argmax(
        network(test_images, verbose=0),
        axis=1
    )

    accuracy = np.mean(predictions == test_labels)

    print(f"Test accuracy: {accuracy:.2%}")
    print("Predictions:", predictions[:20])
    print("Labels:     ", test_labels[:20])

    network.model.summary()


if __name__ == "__main__":
    main()