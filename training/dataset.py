from pathlib import Path

import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms

from configs.config import *


class GTSRBDataset(Dataset):

    def __init__(self, csv_file, root_dir, transform=None):

        self.data = pd.read_csv(csv_file)

        self.root_dir = Path(root_dir)

        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        img_path = self.root_dir / self.data.iloc[idx]["Path"]

        image = Image.open(img_path).convert("RGB")

        label = int(self.data.iloc[idx]["ClassId"])

        if self.transform:
            image = self.transform(image)

        return image, label


train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


def get_dataloaders():

    train_dataset = GTSRBDataset(
        csv_file=DATASET_DIR / "GTSRB" / "Train.csv",
        root_dir=DATASET_DIR / "GTSRB",
        transform=train_transform,
    )

    test_dataset = GTSRBDataset(
        csv_file=DATASET_DIR / "GTSRB" / "Test.csv",
        root_dir=DATASET_DIR / "GTSRB",
        transform=test_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, test_loader