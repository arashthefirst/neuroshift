from nn.neuroshift import *


def train(train_images, train_labels, model_path, epochs=5, batch_size=32, num_classes=10) -> Network:
    return (
            Conv(32, (5, 5))
            >> MaxPooling()

            >> Conv(64, (5, 5))
            >> MaxPooling()

            >> Conv(128, (3, 3))
            >> Conv(128, (3, 3))
            >> Conv(64, (3, 3))
            >> MaxPooling()

            >> Flatten()
            >> FullyConnected(256, activation="relu")
            >> Dropout(0.5)
            >> FullyConnected(256, activation="relu")
            >> Dropout(0.5)
            >> FullyConnected(num_classes)

            >> Network()
            << Network.TrainingConfig(epochs=epochs, batch_size=batch_size)
            << (train_images, train_labels)
            >> model_path
    )
