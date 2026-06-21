import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import torch
from PIL import Image

from torchvision import transforms

from training.models import get_efficientnet

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

IMAGE_SIZE = 224

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


model = get_efficientnet()

model.load_state_dict(
    torch.load(
        "models/efficientnet.pth",
        map_location=DEVICE
    )
)

model.to(DEVICE)

model.eval()


def predict(image):

    image = transform(image)

    image = image.unsqueeze(0)

    image = image.to(DEVICE)

    with torch.no_grad():

        outputs = model(image)

        probs = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted = probs.max(1)

    return (
        predicted.item(),
        confidence.item()
    )