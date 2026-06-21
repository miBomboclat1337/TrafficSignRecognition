import pandas as pd
import matplotlib.pyplot as plt

from configs.config import RESULTS_DIR

df = pd.read_csv(
    RESULTS_DIR / "metrics.csv"
)

df = df.sort_values(
    by="accuracy",
    ascending=False
)

plt.figure(figsize=(8, 5))

plt.bar(
    df["model"],
    df["accuracy"]
)

plt.ylabel("Accuracy")
plt.title("Model Comparison")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "model_comparison.png"
)

plt.show()