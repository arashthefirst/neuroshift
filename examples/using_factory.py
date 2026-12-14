from nn.model.modelfactory import train, ALEX_NET, RESNET50
from examples.models.fashion_mnist import load_fashion_mnist
from pathlib import Path
import numpy as np

from nn.neuroshift import Network

(train_images, train_labels), (
    test_images, test_labels
) = load_fashion_mnist()

model_path = r"C:\Users\arash\Downloads\resnet50.keras"
if Path(model_path).exists():
    network = Network() << model_path
else:
    network = train(RESNET50, train_images, train_labels, model_path, epochs=10, batch_size=32)
    print("Failed to save model.")

prediction = network(test_images[0:100])

print(np.argmax(prediction))
print((test_labels[0:100]))
