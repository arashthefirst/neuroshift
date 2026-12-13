import numpy as np
import tensorflow as tf
import pytest

from neuroshift import (
    Network,
    NNLayer,
    ConvLayer,
    MaxPoolingLayer,
    FlattenLayer,
    FCLayer,
    DepthwiseSeparableConvLayer,
    GlobalAveragePoolingLayer
)


@pytest.fixture
def sample_data():
    rng = np.random.default_rng(42)

    images = rng.random(
        (32, 28, 28, 1), dtype=np.float32
    )

    labels = rng.integers(0, 10, size=32)

    return images, labels


@pytest.fixture
def network():
    return (
        ConvLayer(8, (3, 3))
        >> MaxPoolingLayer()
        >> FlattenLayer()
        >> FCLayer(10)
        >> Network()
    )


def test_layer_chaining():
    c1 = ConvLayer(32, (3, 3))
    p1 = MaxPoolingLayer()
    f1 = FlattenLayer()

    result = c1 >> p1 >> f1

    assert c1.next is p1
    assert p1.next is f1
    assert f1.head is c1
    assert result is f1


def test_network_creation(network):
    assert isinstance(network.model, tf.keras.Sequential)
    assert len(network.model.layers) == 6


def test_conv_layer():
    layer = ConvLayer(32, (3, 3))

    assert len(layer.layers) == 3

    assert isinstance(
        layer.layers[0], tf.keras.layers.Conv2D
    )

    assert isinstance(
        layer.layers[1], tf.keras.layers.BatchNormalization
    )

    assert isinstance(
        layer.layers[2], tf.keras.layers.ReLU
    )


def test_training_config():
    config = Network.TrainingConfig(
        epochs=3,
        batch_size=64
    )

    assert config.epochs == 3
    assert config.batch_size == 64


def test_independent_optimizers():
    config1 = Network.TrainingConfig()
    config2 = Network.TrainingConfig()

    assert config1.optimizer is not config2.optimizer
    assert config1.loss is not config2.loss


def test_configuration_operator(network):
    config = Network.TrainingConfig(epochs=1)

    result = network << config

    assert network.fit_config is config
    assert result is network


def test_training(network, sample_data):
    network << Network.TrainingConfig(
        epochs=1,
        batch_size=8
    ) << sample_data

    assert network.model.built
    assert int(network.model.optimizer.iterations.numpy()) > 0


def test_prediction(network, sample_data):
    images, labels = sample_data

    network << Network.TrainingConfig(
        epochs=1
    ) << sample_data

    predictions = network(images, verbose=0)

    assert predictions.shape == (32, 10)
    assert np.all(np.isfinite(predictions))


def test_save_and_load(network, sample_data, tmp_path):
    images, labels = sample_data

    network << Network.TrainingConfig(
        epochs=1
    ) << sample_data

    filename = str(tmp_path / "test_model.keras")

    original = network(images, verbose=0)

    network >> filename

    loaded = Network() << filename

    restored = loaded(images, verbose=0)

    np.testing.assert_allclose(
        original,
        restored,
        rtol=1e-5,
        atol=1e-6
    )


def test_depthwise_separable_layer():
    layer = DepthwiseSeparableConvLayer(64)

    model = tf.keras.Sequential(layer.layers)

    inputs = tf.zeros((1, 28, 28, 32))

    outputs = model(inputs, training=False)

    assert outputs.shape == (1, 28, 28, 64)


def test_global_average_pooling():
    layer = GlobalAveragePoolingLayer()

    model = tf.keras.Sequential(layer.layers)

    inputs = tf.ones((1, 7, 7, 64))

    outputs = model(inputs)

    assert outputs.shape == (1, 64)

    np.testing.assert_allclose(outputs.numpy(), 1.0)


def test_invalid_layer():
    with pytest.raises(TypeError):
        ConvLayer(32, (3, 3)) >> 100


def test_invalid_training_argument(network):
    with pytest.raises(TypeError):
        network << 100


def test_invalid_filename(network):
    with pytest.raises(TypeError):
        network >> 100


def test_training_without_model(sample_data):
    with pytest.raises(RuntimeError):
        Network() << sample_data


def test_prediction_without_model():
    with pytest.raises(ValueError):
        Network()(np.zeros((1, 28, 28, 1)))