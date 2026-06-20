import torch
import torch.nn as nn
from tqdm import tqdm

from configs.config import DEVICE


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader)

    for images, labels in progress:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = outputs.max(1)

        total += labels.size(0)

        correct += predicted.eq(labels).sum().item()

        progress.set_description(
            f"Loss: {loss.item():.4f}"
        )

    epoch_loss = running_loss / len(loader)

    accuracy = 100.0 * correct / total

    return epoch_loss, accuracy