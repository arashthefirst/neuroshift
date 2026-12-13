# NeuroShift

**Build, train, save, load and execute neural networks using intuitive Python operators.**

NeuroShift is a lightweight, extensible neural network API built on top of TensorFlow and Keras. It introduces an operator-based Domain-Specific Language (DSL) that simplifies the entire neural network development lifecycle.

## Why NeuroShift?

NeuroShift allows developers to focus on neural network architecture rather than repetitive model construction, compilation and training code.

- Intuitive operator-based syntax
- Reusable neural network building blocks
- Integrated batch normalization and activation functions
- Configurable training parameters
- Native Keras model serialization
- CPU and GPU execution through TensorFlow
- Easily extensible architecture

## Installation

Clone the repository:

```bash
git clone https://github.com/arashthefirst/neuroshift.git
cd neuroshift
pip install -e .
```

### Dependencies

- Python 3.10+
- TensorFlow
- NumPy
- Pillow

## Quick Start

### Build, train and save a CNN

```python
from src.neuroshift import *

network = (
        ConvLayer(32, (3, 3))
        >> MaxPoolingLayer()
        >> ConvLayer(64, (3, 3))
        >> MaxPoolingLayer()
        >> FlattenLayer()
        >> FCLayer(128, activation="relu")
        >> FCLayer(10)
        >> Network()
        << Network.TrainingConfig(epochs=5, batch_size=32)
        << (train_images, train_labels)
        >> "cnn.keras"
)
```

The training images and labels should be prepared before executing this example.

### Load a trained model

```python
network = Network() << "cnn.keras"
```

### Make predictions

```python
predictions = network(test_images)
```

### Save a model

```python
network >> "cnn.keras"
```

### Evaluate a model

```python
network.model.evaluate(test_images, test_labels)
```

### Display model architecture

```python
network.model.summary()
```

## Operator Reference

| Operator | Input | Operation |
|---|---|---|
| `>>` | Layer | Connect neural network layers |
| `>>` | Network | Construct a Keras Sequential model |
| `>>` | Filename | Save a complete model |
| `<<` | TrainingConfig | Configure training |
| `<<` | Tuple | Train the network |
| `<<` | Filename | Load a saved model |
| `()` | Input data | Perform inference |

## Supported Layers

| Layer | Description |
|---|---|
| ConvLayer | Convolution, BatchNormalization and ReLU |
| DepthwiseSeparableConvLayer | Depthwise and pointwise convolution |
| MaxPoolingLayer | Spatial downsampling |
| GlobalAveragePoolingLayer | Global spatial averaging |
| FlattenLayer | Flatten multidimensional tensors |
| FCLayer | Fully connected layer |

## MobileNet Example

NeuroShift supports MobileNet-style architectures through depthwise separable convolution.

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
    << Network.TrainingConfig(epochs=5)
    << (train_images, train_labels)
    >> "mobilenet.keras"
)
```

## Training Configuration

Training parameters can be customized without modifying the network architecture.

```python
import tensorflow as tf

config = Network.TrainingConfig(
    epochs=10,
    batch_size=64,
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=True
    )
)

network << config << (train_images, train_labels)
```

## Extending NeuroShift

Custom layers can be introduced by extending the `NNLayer` base class and registering TensorFlow layers.

```python
class DropoutLayer(NNLayer):

    def __init__(self, rate=0.5):
        super().__init__()

        self.layers.append(
            tf.keras.layers.Dropout(rate)
        )
```

The new layer can immediately participate in the operator-based architecture without modifying the core framework.

## Benchmark: Fashion-MNIST

Initial training results on the Fashion-MNIST dataset:

| Epoch | Standard CNN Accuracy | Mini MobileNet Accuracy |
|---|---:|---:|
| 1 | 85.90% | 84.87% |
| 2 | 90.28% | 90.12% |
| 3 | 91.80% | 91.72% |

These are preliminary CPU training results, not test-set accuracy.

## Architecture

NeuroShift provides a high-level abstraction over TensorFlow/Keras.

```text
NeuroShift API
      |
Layer Composition
      |
Keras Sequential Model
      |
TensorFlow Execution Engine
```

TensorFlow manages:

- Forward propagation
- Backpropagation
- Automatic differentiation
- Gradient optimization
- Hardware acceleration
- Model serialization

NeuroShift focuses on simplicity, layer composition and developer productivity.

## Current Limitations

- Currently focused on sequential neural network architectures.
- Arbitrary computational graphs and skip connections are not yet supported.
- Recompiling a loaded model may reset its optimizer state.
- The API is experimental and may change.

## Roadmap

- [x] Operator-based layer composition
- [x] Automatic model compilation
- [x] Configurable training
- [x] Model saving and loading
- [x] Model inference
- [x] Standard CNN architecture
- [x] MobileNet-style architecture
- [X] Residual connections
- [X] ResNet architecture
- [ ] Inception architecture
- [ ] Parallel branches
- [ ] Autoencoders
- [ ] Recurrent neural networks
- [ ] Attention mechanisms
- [ ] Transformer architecture
- [ ] Comprehensive automated testing
- [ ] PyPI distribution

## Philosophy

NeuroShift is not intended to replace TensorFlow or Keras. Instead, it provides an expressive interface that reduces boilerplate and makes neural network experimentation more intuitive.

**Less boilerplate. More architecture.**

## Contributing

Contributions, suggestions, bug reports and architectural improvements are welcome.

## Project Status

Version 0.1.0 — Experimental

Actively under development.

## License

To be determined.
