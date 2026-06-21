import sys
import torch
import torch.nn as nn

from configs.config import *

from training.dataset import get_dataloaders
from training.models import (
    get_resnet18,
    get_densenet121,
    get_mobilenet_v3,
    get_efficientnet,
    get_vit,
)

from training.train import train_one_epoch
from training.validate import validate

from evaluation.evaluate import evaluate_model
from evaluation.save_results import save_metrics


MODELS = {
    "resnet18": get_resnet18,
    "densenet121": get_densenet121,
    "mobilenetv3": get_mobilenet_v3,
    "efficientnet": get_efficientnet,
    "vit": get_vit,
}


def get_model(model_name):

    if model_name not in MODELS:
        raise ValueError(f"Неизвестная модель: {model_name}")

    return MODELS[model_name]()


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print(
            "Использование: python -m training.train_model <model_name>"
        )
        sys.exit()

    model_name = sys.argv[1]

    train_loader, test_loader = get_dataloaders()

    model = get_model(model_name)

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    for epoch in range(EPOCHS):

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        val_loss, val_acc = validate(
            model,
            test_loader,
            criterion,
        )

        print(f"\nEpoch {epoch+1}/{EPOCHS}")

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Acc : {train_acc:.2f}%")

        print(f"Val Loss  : {val_loss:.4f}")
        print(f"Val Acc   : {val_acc:.2f}%")

    metrics = evaluate_model(
        model,
        test_loader
    )

    print("\nМетрики:")

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    save_metrics(
        model_name,
        metrics
    )

    torch.save(
        model.state_dict(),
        MODELS_DIR / f"{model_name}.pth"
    )

    print(
        f"\nМодель сохранена: {model_name}.pth"
    )