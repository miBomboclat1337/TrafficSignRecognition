
from pathlib import Path
import urllib.request
import zipfile

from configs.config import DATASET_DIR

URLS = {
    "train": "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/GTSRB_Final_Training_Images.zip",
    "test": "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/GTSRB_Final_Test_Images.zip",
    "test_gt": "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/GTSRB_Final_Test_GT.zip",
}


def download(url: str, output: Path):
    if output.exists():
        print(f"✔ Уже скачан: {output.name}")
        return

    print(f"Скачиваем {output.name}...")
    urllib.request.urlretrieve(url, output)
    print("✔ Готово")


def unzip(zip_path: Path):
    folder = zip_path.with_suffix("")

    if folder.exists():
        print(f"Уже распакован: {folder.name}")
        return

    print(f"📦 Распаковываем {zip_path.name}...")

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(DATASET_DIR)

    print("Готово")


def main():

    DATASET_DIR.mkdir(exist_ok=True)

    for name, url in URLS.items():

        archive = DATASET_DIR / f"{name}.zip"

        download(url, archive)

        unzip(archive)


if __name__ == "__main__":
    main()