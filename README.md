# NeuroShift

**Build, train, save, load, and run neural networks with intuitive Python operators.**

NeuroShift is a lightweight, extensible neural-network API built on TensorFlow and Keras. It provides an operator-based DSL for composing layers, configuring training, saving models, loading checkpoints, and running inference.

## Features

- Operator-based layer composition
- Standard CNN and fully connected layers
- MobileNet-style depthwise separable convolutions
- Residual and bottleneck residual blocks
- Configurable optimizers, losses, epochs, and batch sizes
- Keras `.keras` model serialization
- CPU and GPU execution through TensorFlow
- Example AlexNet, VGG, MobileNet, and ResNet architectures

## Requirements

- Python 3.10 or later
- TensorFlow
- NumPy
- Pillow

## Installation

Clone and install NeuroShift in editable mode:

```bash
git clone https://github.com/arashthefirst/neuroshift.git
cd neuroshift
pip install -e .
```

For development tools and test dependencies:

```bash
pip install -r requirements-dev.txt
```

## Quick Start

### Build, train, and save a CNN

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
        << Network.TrainingConfig(epochs=5, batch_size=32)
        << (train_images, train_labels)
        >> "cnn.keras"
)
```

Prepare `train_images` and `train_labels` as NumPy arrays or TensorFlow tensors before training.

### Load a model

```python
network = Network() << "cnn.keras"
```

### Run inference

```python
predictions = network(test_images)
```

`Network.__call__` delegates to the underlying Keras model's `predict` method.

### Inspect or evaluate a model

```python
network.model.summary()
network.model.evaluate(test_images, test_labels)
```

## Operator Reference

| Operator | Right-hand value | Action |
|---|---|---|
| `>>` | `NNLayer` | Append a layer to the chain |
| `>>` | `Network` | Build the Keras Sequential model |
| `>>` | `str` | Save the model as a `.keras` file |
| `<<` | `TrainingConfig` | Set epochs, batch size, optimizer, or loss |
| `<<` | `(images, labels)` | Compile and train the network |
| `<<` | `str` | Load a saved model |
| `()` | Input data | Run Keras inference |

## Supported Layers

| Layer | Description |
|---|---|
| `ConvLayer` | Convolution, batch normalization, and ReLU |
| `DepthwiseSeparableConvLayer` | MobileNet-style depthwise convolution and pointwise projection |
| `MaxPoolingLayer` | Maximum spatial pooling |
| `GlobalAveragePoolingLayer` | Spatial dimensions reduced to channel averages |
| `FlattenLayer` | Flatten tensors before fully connected layers |
| `FCLayer` | Dense/Fully connected layer |
| `DropoutLayer` | Dropout regularization |
| `ResidualLayer` | Residual block with an optional projection shortcut |
| `BottleneckResidualLayer` | Expandable bottleneck residual block |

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

Each default configuration creates an independent Adam optimizer and sparse categorical cross-entropy loss.

## Residual Networks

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
        >> Residual(32)
        >> Residual(64, stride=2)
        >> Residual(64)
        >> GlobalAveragePooling()
        >> FullyConnected(10)
        >> Network()
)
```

## MobileNet-Style Architecture

```python
network = (
    ConvLayer(32, (3, 3))
    >> DepthwiseSeparableConvLayer(64)
    >> DepthwiseSeparableConvLayer(128, stride=2)
    >> DepthwiseSeparableConvLayer(128)
    >> DepthwiseSeparableConvLayer(256, stride=2)
    >> DepthwiseSeparableConvLayer(256)
    >> GlobalAveragePoolingLayer()
    >> FCLayer(10)
    >> Network()
)
```

## Model Factory

The model factory provides named example architectures:

```python
from nn.model.modelfactory import (
    train,
    ALEX_NET,
    RESNET18,
    RESNET34,
    RESNET50,
)

network = train(
    ALEX_NET,
    train_images,
    train_labels,
    "alexnet.keras",
    epochs=10,
    batch_size=64,
)
```

Available names include `ALEX_NET`, `MOBILE_NET_V1`, `RESNET18`, `RESNET34`, `RESNET50`, `VGG16`, and `VGG19`.

## Fashion-MNIST Example

```bash
python examples/models/fashion_mnist.py
```

The example loads Fashion-MNIST through `tf.keras.datasets`, builds a CNN, trains it for five epochs, saves it, reloads it, and reports test accuracy.

## Extending NeuroShift

Create custom layers by extending `NNLayer` and supplying Keras layers:

```python
import tensorflow as tf

from nn.neuroshift import NNLayer


class DropoutLayer(NNLayer):
    def __init__(self, rate=0.5):
        super().__init__()
        self.layers.append(tf.keras.layers.Dropout(rate))
```

The custom layer can then participate in the same `>>` operator chain.

## Architecture

```text
NeuroShift API
      |
Operator-Based Layer Chain
      |
Keras Sequential Model
      |
TensorFlow Execution Engine
```

TensorFlow manages forward propagation, backpropagation, automatic differentiation, optimization, hardware acceleration, and model serialization.

## Testing

Run the test suite from the repository root:

```bash
pytest
```

The tests cover layer chaining, model construction, training configuration, training, inference, saving/loading, depthwise separable layers, pooling, and invalid operations.

## Limitations

- NeuroShift currently builds `tf.keras.Sequential` models.
- Arbitrary graphs, skip connections outside residual blocks, and parallel branches are not yet supported.
- Loading a model recompiles only through saved model configuration; retraining uses the configured optimizer and loss.
- The API is experimental and may change.

## Roadmap

- [x] Operator-based layer composition
- [x] Automatic model compilation
- [x] Configurable training
- [x] Model saving and loading
- [x] Model inference
- [x] MobileNet-style layers
- [x] Residual blocks
- [x] ResNet-style examples
- [x] Bottleneck residual blocks
- [x] Dropout and pooling layers
- [ ] Parallel branches
- [ ] Inception-style architectures
- [ ] Autoencoders
- [ ] Recurrent neural networks
- [ ] Attention mechanisms
- [ ] Transformer architectures
- [ ] Comprehensive automated testing
- [ ] PyPI distribution

## Contributing

Contributions, suggestions, bug reports, tests, and architecture improvements are welcome. Please open an issue or submit a pull request.

## Project Status

Version `0.1.0` — Experimental.

Actively under development.

## License

License information has not yet been selected.
