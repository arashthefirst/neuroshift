from tensorflow.python.ops.gen_array_ops import upper_bound

from nn.model.modelfactory import train, ALEX_NET, RESNET50
from examples.models.fashion_mnist import load_fashion_mnist
from pathlib import Path
import numpy as np

from nn.neuroshift import Network

(train_images, train_labels), (
    test_images, test_labels
) = load_fashion_mnist()

model_path = r"C:\Users\arash\Downloads\alex.keras"
if Path(model_path).exists():
    network = Network() << model_path
else:
    network = train(ALEX_NET, train_images, train_labels, model_path, epochs=10, batch_size=64)
    print("Failed to save model.")

up_bnd = 10000
prediction = network(test_images[0:up_bnd])
result_zip = list(zip(np.argmax(prediction, axis=1), test_labels[0:up_bnd]))
for res in result_zip:
    print(f"test {res[0]}: {res[0] == res[1]}")
print("wrong predictions count:")
wrong_count = sum(1 for res in result_zip if res[0] != res[1])
print(wrong_count)
print("Correct predictions count:")
correct_count = sum(1 for res in result_zip if res[0] == res[1])
print(correct_count)
print("accuracy based on test set:", correct_count / len(result_zip))
