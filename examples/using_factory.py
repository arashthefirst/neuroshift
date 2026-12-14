from nn.model.modelfactory import train, ALEX_NET, RESNET50
from examples.models.fashion_mnist import load_fashion_mnist
from pathlib import Path
import numpy as np

from nn.neuroshift import Network

(train_images, train_labels), (
    test_images, test_labels
) = load_fashion_mnist()

model_path = r"C:\alex.keras"
if Path(model_path).exists():
    network = Network() << model_path
else:
    network = train(ALEX_NET, train_images, train_labels, model_path, epochs=10, batch_size=64, number_of_classes=10)

up_bnd = 10000
prediction = network(test_images[:up_bnd])

predicted_labels = np.argmax(prediction, axis=1)
actual_labels = np.asarray(test_labels[:up_bnd]).reshape(-1)

correct_count = np.sum(predicted_labels == actual_labels)
wrong_count = np.sum(predicted_labels != actual_labels)

accuracy = correct_count / len(actual_labels)

print(f"Wrong predictions:   {wrong_count}")
print(f"Correct predictions: {correct_count}")
print(f"Accuracy: {accuracy:.2%}")
