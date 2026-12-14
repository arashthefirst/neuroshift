from nn.neuroshift import *


def train(train_images, train_labels, model_path, epochs=5, batch_size=32) -> Network:
    return (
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
        epochs=epochs,
        batch_size=batch_size
    )
            << (train_images, train_labels)
            >> model_path
    )
