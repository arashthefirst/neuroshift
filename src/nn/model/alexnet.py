from nn.neuroshift import *


def train(train_images, train_labels, model_path, epochs=5, batch_size=32, num_classes=10) -> Network:
    return (
            ConvLayer(32, (5, 5))
            >> MaxPoolingLayer()

            >> ConvLayer(64, (5, 5))
            >> MaxPoolingLayer()

            >> ConvLayer(128, (3, 3))
            >> ConvLayer(128, (3, 3))
            >> ConvLayer(64, (3, 3))
            >> MaxPoolingLayer()

            >> FlattenLayer()
            >> FCLayer(256, activation="relu")
            >> DropoutLayer(0.5)
            >> FCLayer(256, activation="relu")
            >> DropoutLayer(0.5)
            >> FCLayer(num_classes)

            >> Network()
            << Network.TrainingConfig(epochs=epochs, batch_size=batch_size)
            << (train_images, train_labels)
            >> model_path
    )
