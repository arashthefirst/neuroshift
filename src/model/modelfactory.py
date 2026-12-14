import alexnet
import mobilenet_v1
import resnet18
import resnet34
import resnet50
import vgg16
import vgg19

ALEX_NET = "alexnet"
MOBILE_NET_V1 = "mobilenet_v1"
RESNET18 = "resnet18"
RESNET34 = "resnet34"
RESNET50 = "resnet50"
VGG16 = "vgg16"
VGG19 = "vgg19"


def get_available_models():
    return [
        ALEX_NET,
        MOBILE_NET_V1,
        RESNET18,
        RESNET34,
        RESNET50,
        VGG16,
        VGG19
    ]


def train(model_name, train_images, train_labels, model_path, epochs=5, batch_size=32):
    if model_name == ALEX_NET:
        return alexnet.train(train_images, train_labels, model_path, epochs, batch_size)
    elif model_name == MOBILE_NET_V1:
        return mobilenet_v1.train(train_images, train_labels, model_path, epochs, batch_size)
    elif model_name == RESNET18:
        return resnet18.train(train_images, train_labels, model_path, epochs, batch_size)
    elif model_name == RESNET34:
        return resnet34.train(train_images, train_labels, model_path, epochs, batch_size)
    elif model_name == RESNET50:
        return resnet50.train(train_images, train_labels, model_path, epochs, batch_size)
    elif model_name == VGG16:
        return vgg16.train(train_images, train_labels, model_path, epochs, batch_size)
    elif model_name == VGG19:
        return vgg19.train(train_images, train_labels, model_path, epochs, batch_size)
    else:
        raise ValueError("Invalid model name")
