import torch.nn as nn

from torchvision.models import (
    resnet18,
    densenet121,
    mobilenet_v3_small,
)

from timm import create_model

from configs.config import NUM_CLASSES


def get_resnet18():

    model = resnet18(weights="DEFAULT")

    model.fc = nn.Linear(
        model.fc.in_features,
        NUM_CLASSES
    )

    return model


def get_densenet121():

    model = densenet121(weights="DEFAULT")

    model.classifier = nn.Linear(
        model.classifier.in_features,
        NUM_CLASSES
    )

    return model


def get_mobilenet_v3():

    model = mobilenet_v3_small(weights="DEFAULT")

    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features,
        NUM_CLASSES
    )

    return model


def get_efficientnet():

    model = create_model(
        "efficientnet_b0",
        pretrained=True,
        num_classes=NUM_CLASSES,
    )

    return model


def get_vit():

    model = create_model(
        "vit_tiny_patch16_224",
        pretrained=True,
        num_classes=NUM_CLASSES,
    )

    return model