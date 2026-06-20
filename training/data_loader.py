from torchvision import transforms
from torchvision.datasets import GTSRB
from torch.utils.data import DataLoader

from configs.config import *

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomRotation(10),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


def get_dataloaders():

    train_dataset = GTSRB(
        root=DATASET_DIR,
        split="train",
        download=True,
        transform=train_transform,
    )

    test_dataset = GTSRB(
        root=DATASET_DIR,
        split="test",
        download=True,
        transform=test_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    return train_loader, test_loader