
import pandas as pd
from pathlib import Path

DATASETS = {
    "MIMIC": Path(r"D:\output\mimic\training_ready\train.xlsx"),
    "NHI": Path(r"D:\output\nhi\training_ready\train.xlsx")
}

LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Pneumonia",
    "No Finding"
]

for dataset_name, file_path in DATASETS.items():

    df = pd.read_excel(file_path)

    print("\n" + "=" * 70)
    print(f"{dataset_name}: CLASS IMBALANCE ANALYSIS")
    print("=" * 70)

    for label in LABELS:

        positive = (df[label] == 1).sum()
        negative = (df[label] == 0).sum()

        pos_percentage = positive / len(df) * 100
        neg_percentage = negative / len(df) * 100

        pos_weight = negative / positive if positive > 0 else float("inf")

        print(f"\nLabel: {label}")
        print("Positive samples:", positive)
        print("Negative samples:", negative)
        print(f"Positive percentage: {pos_percentage:.2f}%")
        print(f"Negative percentage: {neg_percentage:.2f}%")
        print(f"Suggested pos_weight: {pos_weight:.4f}")

print("\nClass imbalance analysis completed.")
