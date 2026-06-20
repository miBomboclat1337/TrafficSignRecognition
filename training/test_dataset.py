from training.dataset import get_dataloaders

train_loader, test_loader = get_dataloaders()

print(f"Train batches: {len(train_loader)}")
print(f"Test batches : {len(test_loader)}")

images, labels = next(iter(train_loader))

print("Images shape:", images.shape)
print("Labels shape:", labels.shape)