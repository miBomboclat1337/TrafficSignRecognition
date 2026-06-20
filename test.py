import torch

print("PyTorch:", torch.__version__)
print("MPS доступен:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Используется Apple GPU (Metal)")
else:
    device = torch.device("cpu")
    print("Используется CPU")