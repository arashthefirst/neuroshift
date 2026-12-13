import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="NeuroShift")
class BottleneckResidualBlock(tf.keras.layers.Layer):

    def __init__(
            self,
            num_filter: int,
            kernel_size: tuple[int, int] = (3, 3),
            stride: int = 1,
            expansion: int = 4,
            **kwargs
    ):
        super().__init__(**kwargs)

        self.num_filter = num_filter
        self.kernel_size = kernel_size
        self.stride = stride
        self.expansion = expansion

        self.output_channels = num_filter * expansion

        # 1. Channel reduction
        self.conv1 = tf.keras.layers.Conv2D(
            filters=num_filter,
            kernel_size=(1, 1),
            strides=1,
            padding="same",
            use_bias=False
        )

        self.bn1 = tf.keras.layers.BatchNormalization()
        self.relu1 = tf.keras.layers.ReLU()

        # 2. Spatial convolution
        self.conv2 = tf.keras.layers.Conv2D(
            filters=num_filter,
            kernel_size=kernel_size,
            strides=stride,
            padding="same",
            use_bias=False
        )

        self.bn2 = tf.keras.layers.BatchNormalization()
        self.relu2 = tf.keras.layers.ReLU()

        # 3. Channel expansion
        self.conv3 = tf.keras.layers.Conv2D(
            filters=self.output_channels,
            kernel_size=(1, 1),
            strides=1,
            padding="same",
            use_bias=False
        )

        self.bn3 = tf.keras.layers.BatchNormalization()

        # Shortcut
        self.shortcut = None

        self.add = tf.keras.layers.Add()
        self.relu3 = tf.keras.layers.ReLU()

    def build(self, input_shape):

        input_channels = input_shape[-1]

        # Projection shortcut
        if (
                input_channels != self.output_channels
                or self.stride != 1
        ):
            self.shortcut = tf.keras.Sequential([
                tf.keras.layers.Conv2D(
                    filters=self.output_channels,
                    kernel_size=(1, 1),
                    strides=self.stride,
                    padding="same",
                    use_bias=False
                ),
                tf.keras.layers.BatchNormalization()
            ])

            self.shortcut.build(input_shape)

        # First convolution
        self.conv1.build(input_shape)
        shape = self.conv1.compute_output_shape(input_shape)
        self.bn1.build(shape)

        # Second convolution
        self.conv2.build(shape)
        shape = self.conv2.compute_output_shape(shape)
        self.bn2.build(shape)

        # Third convolution
        self.conv3.build(shape)
        shape = self.conv3.compute_output_shape(shape)
        self.bn3.build(shape)

        super().build(input_shape)

    def call(self, inputs, training=None):

        residual = inputs

        # Reduce channels
        x = self.conv1(inputs)
        x = self.bn1(x, training=training)
        x = self.relu1(x)

        # Extract spatial features
        x = self.conv2(x)
        x = self.bn2(x, training=training)
        x = self.relu2(x)

        # Expand channels
        x = self.conv3(x)
        x = self.bn3(x, training=training)

        # Projection shortcut if necessary
        if self.shortcut is not None:
            residual = self.shortcut(
                residual, training=training
            )

        # Residual addition
        x = self.add([x, residual])

        return self.relu3(x)

    def get_config(self):

        config = super().get_config()

        config.update({
            "num_filter": self.num_filter,
            "kernel_size": self.kernel_size,
            "stride": self.stride,
            "expansion": self.expansion
        })

        return config
