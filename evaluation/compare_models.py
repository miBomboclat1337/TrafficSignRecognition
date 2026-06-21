import pandas as pd

from configs.config import RESULTS_DIR

df = pd.read_csv(
    RESULTS_DIR / "metrics.csv"
)

df = df.sort_values(
    by="accuracy",
    ascending=False
)

print("\nРейтинг моделей:\n")

print(
    df[[
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1"
    ]]
)

best_model = df.iloc[0]

print("\nЛучшая модель:")

print(
    f"{best_model['model']} "
    f"(Accuracy={best_model['accuracy']:.4f})"
)