from configs.config import *
from training.data_loader import get_dataloaders

print("=" * 60)
print("Traffic Sign Recognition")
print("=" * 60)

print(f"Устройство: {DEVICE}")

print("\nЗагружаем датасет...")

train_loader, test_loader = get_dataloaders()

print(f"Train batches: {len(train_loader)}")
print(f"Test batches : {len(test_loader)}")