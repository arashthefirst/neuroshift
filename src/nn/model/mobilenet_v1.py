from nn.neuroshift import (
    ConvLayer,
    DepthwiseSeparableConvLayer,
    GlobalAveragePoolingLayer,
    FCLayer
)
from nn.neuroshift import Network


def train(train_images, train_labels, model_path, epochs=5, batch_size=32) -> Network:
    return (
            ConvLayer(32, (3, 3))
            >> DepthwiseSeparableConvLayer(64)
            >> DepthwiseSeparableConvLayer(128, stride=2)
            >> DepthwiseSeparableConvLayer(128)
            >> DepthwiseSeparableConvLayer(256, stride=2)
            >> DepthwiseSeparableConvLayer(256)
            >> GlobalAveragePoolingLayer()
            >> FCLayer(10)
            >> Network()
            << Network.TrainingConfig(epochs=epochs, batch_size=batch_size)
            << (train_images, train_labels)
            >> model_path
    )
