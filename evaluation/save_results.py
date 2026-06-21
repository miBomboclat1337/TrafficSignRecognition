from pathlib import Path

import pandas as pd

from configs.config import RESULTS_DIR


def save_metrics(model_name, metrics):

    file_path = RESULTS_DIR / "metrics.csv"

    row = {
        "model": model_name,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
    }

    if file_path.exists():

        df = pd.read_csv(file_path)

        df = pd.concat(
            [df, pd.DataFrame([row])],
            ignore_index=True
        )

    else:

        df = pd.DataFrame([row])

    df.to_csv(
        file_path,
        index=False
    )

    print("\nРезультаты сохранены:")
    print(file_path)