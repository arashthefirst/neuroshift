from nn.neuroshift import *


def train(train_images, train_labels, model_path, epochs=5, batch_size=32, num_classes=10) -> Network:
    return (
            ConvLayer(32, (3, 3))

            # Stage 1 - 3 blocks
            >> Residual(32)
            >> Residual(32)
            >> Residual(32)

            # Stage 2 - 4 blocks
            >> Residual(64, stride=2)
            >> Residual(64)
            >> Residual(64)
            >> Residual(64)

            # Stage 3 - 6 blocks
            >> Residual(128, stride=2)
            >> Residual(128)
            >> Residual(128)
            >> Residual(128)
            >> Residual(128)
            >> Residual(128)

            # Stage 4 - 3 blocks
            >> Residual(256, stride=2)
            >> Residual(256)
            >> Residual(256)

            >> GlobalAveragePooling()
            >> FullyConnected(num_classes)

            >> Network()
            << Network.TrainingConfig(epochs=epochs, batch_size=batch_size)
            << (train_images, train_labels)
            >> model_path
    )
