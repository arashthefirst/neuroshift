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
git clone <repository-url>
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
from neuroshift import *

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
