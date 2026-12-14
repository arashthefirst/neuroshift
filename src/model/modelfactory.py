import alexnet
import mobilenet_v1
import resnet18
import resnet34
import resnet50
import vgg16
import vgg19


def get_available_models():
    return [
        "alexnet",
        "mobilenet_v1",
        "resnet18",
        "resnet34",
        "resnet50",
        "vgg16",
        "vgg19"
    ]


def train(model_name, train_images, train_labels, model_path):
    if model_name == "alexnet":
        return alexnet.train(train_images, train_labels, model_path)
    elif model_name == "mobilenet_v1":
        return mobilenet_v1.train(train_images, train_labels, model_path)
    elif model_name == "resnet18":
        return resnet18.train(train_images, train_labels, model_path)
    elif model_name == "resnet34":
        return resnet34.train(train_images, train_labels, model_path)
    elif model_name == "resnet50":
        return resnet50.train(train_images, train_labels, model_path)
    elif model_name == "vgg16":
        return vgg16.train(train_images, train_labels, model_path)
    elif model_name == "vgg19":
        return vgg19.train(train_images, train_labels, model_path)
    else:
        raise ValueError("Invalid model name")
