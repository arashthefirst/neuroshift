from nn.neuroshift import *


def train(train_images, train_labels, model_path, epochs=5, batch_size=32, num_classes=10) -> Network:
    return (
            Conv(32, (3, 3))

            # Stage 1 â€” 3 bottleneck blocks
            >> BottleneckResidual(32)
            >> BottleneckResidual(32)
            >> BottleneckResidual(32)

            # Stage 2 â€” 4 bottleneck blocks
            >> BottleneckResidual(64, stride=2)
            >> BottleneckResidual(64)
            >> BottleneckResidual(64)
            >> BottleneckResidual(64)

            # Stage 3 â€” 6 bottleneck blocks
            >> BottleneckResidual(128, stride=2)
            >> BottleneckResidual(128)
            >> BottleneckResidual(128)
            >> BottleneckResidual(128)
            >> BottleneckResidual(128)
            >> BottleneckResidual(128)

            # Stage 4 â€” 3 bottleneck blocks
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
