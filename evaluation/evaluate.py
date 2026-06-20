import torch

from configs.config import DEVICE


def predict(
    model,
    loader,
):

    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            outputs = model(images)

            _, predicted = outputs.max(1)

            y_true.extend(
                labels.numpy()
            )

            y_pred.extend(
                predicted.cpu().numpy()
            )

    return y_true, y_pred