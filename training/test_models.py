from training.models import *

models = {
    "ResNet18": get_resnet18(),
    "DenseNet121": get_densenet121(),
    "MobileNetV3": get_mobilenet_v3(),
    "EfficientNet-B0": get_efficientnet(),
    "ViT": get_vit(),
}

for name, model in models.items():

    params = sum(
        p.numel()
        for p in model.parameters()
    )

    print(f"{name}: {params:,} параметров")