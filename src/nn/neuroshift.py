import tensorflow as tf
import numpy as np
from PIL import Image

from nn.bottleresblock import BottleneckResidualBlock
from nn.resblock import ResidualBlock

__version__ = "0.1.0"


class Network:
    class TrainingConfig:
        def __init__(self, epochs=5,
                     batch_size=32,
                     optimizer=None,
                     loss=None):
            self.epochs = epochs
            self.batch_size = batch_size

            self.optimizer = (
                tf.keras.optimizers.Adam()
                if optimizer is None else optimizer
            )

            self.loss = (
                tf.keras.losses.SparseCategoricalCrossentropy(
                    from_logits=True
                )
                if loss is None else loss
            )

    def __init__(self):
        self.model = None
        self.fit_config = self.TrainingConfig()

    def __lshift__(self, other: tuple[np.ndarray, np.ndarray] | TrainingConfig | str):
        if isinstance(other, str):
            self.model = tf.keras.models.load_model(other)
            return self

        if isinstance(other, self.TrainingConfig):
            self.fit_config = other
            return self

        if not isinstance(other, tuple) or len(other) != 2:
            raise TypeError("Expected (images, labels)")

        if self.model is None:
            raise RuntimeError("Network has not been built or loaded")

        train, labels = other
        self.model.compile(optimizer=self.fit_config.optimizer, loss=self.fit_config.loss, metrics=['accuracy'])
        self.model.fit(train, labels, epochs=self.fit_config.epochs, batch_size=self.fit_config.batch_size)
        return self

    def __rshift__(self, filename: str):
        if not isinstance(filename, str):
            raise TypeError("Expected a string")
        self.model.save(filename)
        return self

    def __call__(self, *args, **kwargs):
        if self.model is None:
            raise ValueError("Model is not defined")
        return self.model.predict(*args, **kwargs)

    def add_to_sequential(self, head):
        current = head
        layers = []
        while current:
            layers.append(current)
            current = current.next
        self.model = tf.keras.Sequential([f for layer in layers for f in layer.layers])
        return self


class NNLayer:

    def __init__(self):
        self.next = None
        self.head = self
        self.layers = []

    def __rshift__(self, other):
        if isinstance(other, Network):
            return other.add_to_sequential(self.head)

        if not isinstance(other, NNLayer | Network):
            raise TypeError(f"Expected an NNLayer or Network, got {type(other).__name__}")
        else:
            self.next = other
            other.head = self.head
            return other


class ConvLayer(NNLayer):
    def __init__(self, num_filter: int, kernel_size: tuple[int, int], stride: int = 1,
                 padding: str = "same"):
        super().__init__()

        self.conv = tf.keras.layers.Conv2D(
            filters=num_filter,
            kernel_size=kernel_size,
            padding=padding,
            strides=stride,
            use_bias=False
        )

        self.bn = tf.keras.layers.BatchNormalization()
        self.relu = tf.keras.layers.ReLU()
        self.layers.append(self.conv)
        self.layers.append(self.bn)
        self.layers.append(self.relu)

    @staticmethod
    def load_image(path: str):
        img = np.array(
            Image.open(path).convert("RGB"),
            dtype=np.float32
        )

        img = np.expand_dims(img, axis=0)
        img /= 255.0
        return img


class MaxPoolingLayer(NNLayer):

    def __init__(self, pool_size: tuple[int, int] = (2, 2), stride: int = 2, padding: str = "valid"):
        super().__init__()
        self.max = tf.keras.layers.MaxPool2D(
            pool_size=pool_size,
            strides=stride,
            padding=padding
        )
        self.layers.append(self.max)


class FCLayer(NNLayer):

    def __init__(self, units: int, activation=None):
        super().__init__()
        self.layers = []
        self.dense = tf.keras.layers.Dense(
            units=units,
            activation=activation
        )
        self.layers.append(self.dense)


class DropoutLayer(NNLayer):

    def __init__(self, rate: float = 0.5):
        super().__init__()

        self.layers.append(
            tf.keras.layers.Dropout(rate=rate)
        )


class DepthwiseSeparableConvLayer(NNLayer):

    def __init__(self, num_filter: int,
                 kernel_size=(3, 3),
                 stride=1,
                 padding="same"):
        super().__init__()

        self.layers = [
            tf.keras.layers.DepthwiseConv2D(
                kernel_size=kernel_size,
                strides=stride,
                padding=padding,
                depth_multiplier=1,
                use_bias=False
            ),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(max_value=6.0),

            tf.keras.layers.Conv2D(
                filters=num_filter,
                kernel_size=(1, 1),
                padding="same",
                use_bias=False
            ),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(max_value=6.0)
        ]


class FlattenLayer(NNLayer):

    def __init__(self):
        super().__init__()
        self.flatten = tf.keras.layers.Flatten()
        self.layers.append(self.flatten)


class GlobalAveragePoolingLayer(NNLayer):

    def __init__(self):
        super().__init__()

        self.layers.append(
            tf.keras.layers.GlobalAveragePooling2D()
        )


class ResidualLayer(NNLayer):

    def __init__(self, num_filter: int, stride: int = 1):
        super().__init__()

        self.layers.append(
            ResidualBlock(
                num_filter=num_filter,
                stride=stride
            )
        )


class BottleneckResidualLayer(NNLayer):

    def __init__(
            self,
            num_filter: int,
            kernel_size: tuple[int, int] = (3, 3),
            stride: int = 1,
            expansion: int = 4
    ):
        super().__init__()

        self.layers.append(
            BottleneckResidualBlock(
                num_filter=num_filter,
                kernel_size=kernel_size,
                stride=stride,
                expansion=expansion
            )
        )
