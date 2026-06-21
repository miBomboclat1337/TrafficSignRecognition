import torch
import torch.nn as nn

from configs.config import *

from training.dataset import (
    get_dataloaders
)

from training.models import (
    get_resnet18
)

from training.train import (
    train_one_epoch
)

from training.validate import (
    validate
)

train_loader, test_loader = get_dataloaders()

model = get_resnet18()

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

    print(
        f"\nEpoch {epoch+1}/{EPOCHS}"
    )

    print(
        f"Train Loss: {train_loss:.4f}"
    )

    print(
        f"Train Acc : {train_acc:.2f}%"
    )

    print(
        f"Val Loss  : {val_loss:.4f}"
    )

    print(
        f"Val Acc   : {val_acc:.2f}%"
    )

torch.save(
    model.state_dict(),
    MODELS_DIR / "resnet18.pth"
)

from evaluation.evaluate import evaluate_model
from evaluation.save_results import save_metrics

metrics = evaluate_model(
    model,
    test_loader
)

print("\nМетрики:")

for key, value in metrics.items():
    print(f"{key}: {value:.4f}")

save_metrics(
    "ResNet18",
    metrics
)

print(
    "\nМодель сохранена."
)