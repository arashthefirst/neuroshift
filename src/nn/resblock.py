import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="NeuroShift")
class ResidualBlock(tf.keras.layers.Layer):

    def __init__(self, num_filter: int, stride: int = 1, **kwargs):
        super().__init__(**kwargs)

        self.num_filter = num_filter
        self.stride = stride

        # Main path
        self.conv1 = tf.keras.layers.Conv2D(
            filters=num_filter,
            kernel_size=(3, 3),
            strides=stride,
            padding="same",
            use_bias=False
        )

        self.bn1 = tf.keras.layers.BatchNormalization()
        self.relu1 = tf.keras.layers.ReLU()

        self.conv2 = tf.keras.layers.Conv2D(
            filters=num_filter,
            kernel_size=(3, 3),
            strides=1,
            padding="same",
            use_bias=False
        )

        self.bn2 = tf.keras.layers.BatchNormalization()

        self.shortcut = None
        self.add = tf.keras.layers.Add()
        self.relu2 = tf.keras.layers.ReLU()

    def build(self, input_shape):

        input_channels = input_shape[-1]

        # Projection shortcut when dimensions differ
        if input_channels != self.num_filter or self.stride != 1:
            self.shortcut = tf.keras.Sequential([
                tf.keras.layers.Conv2D(
                    filters=self.num_filter,
                    kernel_size=(1, 1),
                    strides=self.stride,
                    padding="same",
                    use_bias=False
                ),
                tf.keras.layers.BatchNormalization()
            ])

            self.shortcut.build(input_shape)

        self.conv1.build(input_shape)
        shape = self.conv1.compute_output_shape(input_shape)

        self.bn1.build(shape)
        self.conv2.build(shape)
        self.bn2.build(self.conv2.compute_output_shape(shape))

        super().build(input_shape)

    def call(self, inputs, training=None):

        # Preserve the original input
        residual = inputs

        # Main convolutional path
        x = self.conv1(inputs)
        x = self.bn1(x, training=training)
        x = self.relu1(x)

        x = self.conv2(x)
        x = self.bn2(x, training=training)

        # Adjust shortcut dimensions if necessary
        if self.shortcut is not None:
            residual = self.shortcut(
                residual, training=training
            )

        # Residual addition
        x = self.add([x, residual])

        return self.relu2(x)

    def get_config(self):
        config = super().get_config()

        config.update({
            "num_filter": self.num_filter,
            "stride": self.stride
        })

        return config
