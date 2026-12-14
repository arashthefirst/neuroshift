from nn.neuroshift import *


def train(train_images, train_labels, model_path, epochs=5, batch_size=32) -> Network:
    return (
        # Initial convolution
            ConvLayer(32, (3, 3))

            # Stage 1
            >> ResidualLayer(32)
            >> ResidualLayer(32)

            # Stage 2
            >> ResidualLayer(64, stride=2)
            >> ResidualLayer(64)

            # Stage 3
            >> ResidualLayer(128, stride=2)
            >> ResidualLayer(128)

            # Stage 4
            >> ResidualLayer(256, stride=2)
            >> ResidualLayer(256)

            # Classification
            >> GlobalAveragePoolingLayer()
            >> FCLayer(10)

            >> Network()
            << Network.TrainingConfig(epochs=epochs, batch_size=batch_size)
            << (train_images, train_labels)
            >> model_path
    )
