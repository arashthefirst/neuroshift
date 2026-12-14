from nn.model.modelfactory import train, ALEX_NET
from examples.models.fashion_mnist import load_fashion_mnist

(train_images, train_labels), (
    test_images, test_labels
) = load_fashion_mnist()

train(ALEX_NET, train_images, train_labels, r"C:\Users\arash\Downloads\alex.keras", epochs=10, batch_size=64)
