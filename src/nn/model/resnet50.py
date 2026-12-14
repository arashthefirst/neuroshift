from nn.neuroshift import *


def train(train_images, train_labels, model_path, epochs=5, batch_size=32) -> Network:
    return (
            ConvLayer(32, (3, 3))

            # Stage 1 — 3 bottleneck blocks
            >> BottleneckResidualLayer(32)
            >> BottleneckResidualLayer(32)
            >> BottleneckResidualLayer(32)

            # Stage 2 — 4 bottleneck blocks
            >> BottleneckResidualLayer(64, stride=2)
            >> BottleneckResidualLayer(64)
            >> BottleneckResidualLayer(64)
            >> BottleneckResidualLayer(64)

            # Stage 3 — 6 bottleneck blocks
            >> BottleneckResidualLayer(128, stride=2)
            >> BottleneckResidualLayer(128)
            >> BottleneckResidualLayer(128)
            >> BottleneckResidualLayer(128)
            >> BottleneckResidualLayer(128)
            >> BottleneckResidualLayer(128)

            # Stage 4 — 3 bottleneck blocks
            >> BottleneckResidualLayer(256, stride=2)
            >> BottleneckResidualLayer(256)
            >> BottleneckResidualLayer(256)

            # Classification head
            >> GlobalAveragePoolingLayer()
            >> FCLayer(10)

            >> Network()
            << Network.TrainingConfig(
        epochs=epochs,
        batch_size=batch_size
    )
            << (train_images, train_labels)
            >> model_path
    )
