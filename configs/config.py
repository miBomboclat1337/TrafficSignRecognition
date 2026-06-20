from pathlib import Path
import torch



ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = ROOT_DIR / "dataset"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
HISTORY_DIR = ROOT_DIR / "history"


for folder in [
    DATASET_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    HISTORY_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)

# ==========================
# Выбор устройства
# ==========================

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")



IMAGE_SIZE = 224
NUM_CLASSES = 43

BATCH_SIZE = 32
EPOCHS = 10

LEARNING_RATE = 0.001

RANDOM_SEED = 42