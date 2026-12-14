import nn.model.alexnet as alex_net
import nn.model.mobilenet_v1 as mobilenet_v1
import nn.model.resnet18 as resnet18
import nn.model.resnet34 as resnet34
import nn.model.resnet50 as resnet50
import nn.model.vgg16 as vgg16
import nn.model.vgg19 as vgg19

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


def train(model_name, train_images, train_labels, model_path, epochs=5, batch_size=32, number_of_classes=10):
    if model_name == ALEX_NET:
        return alex_net.train(train_images, train_labels, model_path, epochs, batch_size, number_of_classes)
    elif model_name == MOBILE_NET_V1:
        return mobilenet_v1.train(train_images, train_labels, model_path, epochs, batch_size, number_of_classes)
    elif model_name == RESNET18:
        return resnet18.train(train_images, train_labels, model_path, epochs, batch_size, number_of_classes)
    elif model_name == RESNET34:
        return resnet34.train(train_images, train_labels, model_path, epochs, batch_size, number_of_classes)
    elif model_name == RESNET50:
        return resnet50.train(train_images, train_labels, model_path, epochs, batch_size, number_of_classes)
    elif model_name == VGG16:
        return vgg16.train(train_images, train_labels, model_path, epochs, batch_size, number_of_classes)
    elif model_name == VGG19:
        return vgg19.train(train_images, train_labels, model_path, epochs, batch_size, number_of_classes)
    else:
        raise ValueError(f"Invalid model name selected. Choose one of these: {get_available_models()} ")
