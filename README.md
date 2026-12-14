# NeuroShift

**A declarative neural-network API for TensorFlow and Keras.**

NeuroShift lets you compose Keras layers with Python operators, configure and train a model, save and reload it, and run inference.

## Features

- Chain layers with `>>`
- Configure, train, save, and load models with `<<` and `>>`
- Run prediction with `Network(...)`
- TensorFlow/Keras convolution, pooling, dense, dropout, residual, and depthwise-separable layers
- `.keras` model serialization
- Named AlexNet, VGG, MobileNet, and ResNet-style examples
- Fashion-MNIST and factory examples

## Requirements

- Python 3.10 or later
- TensorFlow
- NumPy
- Pillow (used by `Conv.load_image`)

## Installation

```bash
git clone https://github.com/arashthefirst/neuroshift.git
cd neuroshift
python -m pip install -e .
```

For test and development tools:

```bash
python -m pip install -r requirements-dev.txt
```

## Quick Start

```python
from nn.neuroshift import (
    Conv,
    MaxPooling,
    Flatten,
    FullyConnected,
    Network,
)

network = (
    Conv(32, (3, 3))
    >> MaxPooling()
    >> Conv(64, (3, 3))
    >> MaxPooling()
    >> Flatten()
    >> FullyConnected(128, activation="relu")
    >> FullyConnected(10)
    >> Network()
)

network << Network.TrainingConfig(epochs=5, batch_size=32)
network << (train_images, train_labels)
network >> "cnn.keras"
```

`train_images` and `train_labels` should be NumPy arrays or TensorFlow tensors. Labels must be suitable for `SparseCategoricalCrossentropy` (integer class IDs by default).

## Load and Use a Model

```python
network = Network() << "cnn.keras"
predictions = network(test_images, verbose=0)

network.model.summary()
network.model.evaluate(test_images, test_labels)
```

Calling `Network` delegates to `tf.keras.Model.predict`.

## Operators

| Operator | Right-hand value | Action |
|---|---|---|
| `>>` | `NNLayer` | Append a layer to the chain |
| `>>` | `Network` | Build a `tf.keras.Sequential` model |
| `>>` | `str` | Save the model as a `.keras` file |
| `<<` | `TrainingConfig` | Set training settings |
| `<<` | `(images, labels)` | Compile and train the model |
| `<<` | `str` | Load a saved Keras model |
| `()` | Input data | Run prediction |

The data tuple and training configuration must be applied to a `Network` instance. Building or loading a model is required before training.

## Public Layer Classes

| Class | Description |
|---|---|
| `Conv` | Conv2D, batch normalization, and ReLU |
| `DepthwiseSeparableConv` | Depthwise convolution, pointwise projection, batch normalization, and ReLU6 |
| `MaxPooling` | Maximum spatial pooling |
| `GlobalAveragePooling` | Reduces spatial dimensions to channel averages |
| `Flatten` | Flattens feature tensors |
| `FullyConnected` | Keras dense/Fully connected layer |
| `Dropout` | Dropout regularization |
| `Residual` | Two-convolution residual block with a projection shortcut when needed |
| `BottleneckResidual` | 1x1 reduce, 3x3 convolution, 1x1 expand residual block |
| `NNLayer` | Base class for custom layers |

For example:

```python
from nn.neuroshift import (
    Conv,
    Residual,
    GlobalAveragePooling,
    FullyConnected,
    Network,
)

network = (
    Conv(32, (3, 3))
    >> Residual(32)
    >> Residual(64, stride=2)
    >> Residual(64)
    >> GlobalAveragePooling()
    >> FullyConnected(10)
    >> Network()
)
```

## Training Configuration

```python
import tensorflow as tf

config = Network.TrainingConfig(
    epochs=10,
    batch_size=64,
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
)

network << config << (train_images, train_labels)
```

The default configuration creates a new Adam optimizer and `SparseCategoricalCrossentropy(from_logits=True)` for every instance.

Training calls `model.compile(...)` and `model.fit(...)`, with `accuracy` as the metric.

## Custom Layers

Subclass `NNLayer` and append Keras layers to `layers`:

```python
import tensorflow as tf

from nn.neuroshift import NNLayer


class ChannelShuffle(NNLayer):
    def __init__(self):
        super().__init__()
        self.layers.append(tf.keras.layers.Activation("relu"))
```

The custom layer can be used in an existing `>>` chain:

```python
network = Conv(16, (3, 3)) >> ChannelShuffle() >> Network()
```

## Image Input

`Conv.load_image` provides a small RGB image-loading helper:

```python
image = Conv.load_image("photo.jpg")
predictions = network(image)
```

The helper converts an image to RGB, adds a batch dimension, and normalizes pixel values to `[0, 1]`.

## Model Factory

```python
from nn.model.modelfactory import (
    train,
    get_available_models,
    ALEX_NET,
    RESNET18,
)

print(get_available_models())

network = train(
    ALEX_NET,
    train_images,
    train_labels,
    "alexnet.keras",
    epochs=10,
    batch_size=64,
)
```

Available model names:

- `ALEX_NET`
- `MOBILE_NET_V1`
- `RESNET18`
- `RESNET34`
- `RESNET50`
- `VGG16`
- `VGG19`

The factory is implemented in `src/nn/model/modelfactory.py`. Its individual model modules define named `train(...)` functions and can also be used directly where compatible.

## Examples

Run the Fashion-MNIST CNN example:

```bash
python examples/models/fashion_mnist.py
```

That example:

1. Downloads/loads Fashion-MNIST through `tf.keras.datasets`.
2. Normalizes images to `[0, 1]` and adds a channel dimension.
3. Builds, trains, and saves `fashion_cnn.keras`.
4. Reloads the model and reports test accuracy.

Run the factory example:

```bash
python examples/using_factory.py
```

The factory example trains or loads an AlexNet-style model and reports accuracy over up to 10,000 test samples.

## Architecture

```text
NNLayer chain
    |
    v
Network.add_to_sequential()
    |
    v
tf.keras.Sequential
    |
    v
TensorFlow execution
```

## Testing

```bash
pytest
```

The test suite covers layer chaining, model construction, training configuration and execution, prediction, save/load round trips, depthwise-separable and pooling layers, and invalid operations.

Development tools are listed in `requirements-dev.txt`:

- pytest and pytest-cov
- Ruff
- Matplotlib
- build and twine

## Limitations

- NeuroShift builds sequential `tf.keras.Sequential` models.
- Skip connections are supported by the provided residual blocks, but arbitrary graph or parallel-branch APIs are not implemented.
- Recurrent, attention, and transformer layers are not currently exposed.
- `Network` uses sparse categorical cross-entropy and integer labels by default.
- Model loading is performed with `tf.keras.models.load_model`.
- The model example modules contain legacy-style names in some places; use the `nn.neuroshift` public classes shown above for current operator-based composition.

## Project Status

- Package version: `0.1.0`
- Experimental API
- License not yet selected

## Contributing

Contributions, bug reports, tests, and example improvements are welcome. Open an issue or submit a pull request.
