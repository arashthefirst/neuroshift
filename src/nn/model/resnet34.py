from nn.neuroshift import *


def train(train_images, train_labels, model_path, epochs=5, batch_size=32) -> Network:
    return (
            ConvLayer(32, (3, 3))

            # Stage 1 - 3 blocks
            >> ResidualLayer(32)
            >> ResidualLayer(32)
            >> ResidualLayer(32)

            # Stage 2 - 4 blocks
            >> ResidualLayer(64, stride=2)
            >> ResidualLayer(64)
            >> ResidualLayer(64)
            >> ResidualLayer(64)

            # Stage 3 - 6 blocks
            >> ResidualLayer(128, stride=2)
            >> ResidualLayer(128)
            >> ResidualLayer(128)
            >> ResidualLayer(128)
            >> ResidualLayer(128)
            >> ResidualLayer(128)

            # Stage 4 - 3 blocks
            >> ResidualLayer(256, stride=2)
            >> ResidualLayer(256)
            >> ResidualLayer(256)

            >> GlobalAveragePoolingLayer()
            >> FCLayer(10)

            >> Network()
            << Network.TrainingConfig(epochs=epochs, batch_size=batch_size)
            << (train_images, train_labels)
            >> model_path
    )
