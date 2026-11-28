
import pandas as pd
from pathlib import Path

DATASETS = {
    "MIMIC": Path(r"D:\output\mimic\final_splits"),
    "NHI": Path(r"D:\output\nhi\final_splits")
}

SPLITS = ["train", "validation", "test"]

LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Pneumonia",
    "No Finding"
]

for dataset_name, folder in DATASETS.items():

    print("\n" + "=" * 75)
    print(f"{dataset_name}: LABEL VALUE AUDIT")
    print("=" * 75)

    for split in SPLITS:

        df = pd.read_excel(folder / f"{split}.xlsx")

        print(f"\n{split.upper()} | Total records: {len(df)}")
        print("-" * 75)

        for label in LABELS:

            values = df[label]

            positive = (values == 1).sum()
            negative = (values == 0).sum()
            uncertain = (values == -1).sum()
            missing = values.isna().sum()
            other = len(values) - positive - negative - uncertain - missing

            print(f"\n{label}")
            print("  Positive (1):", positive)
            print("  Negative (0):", negative)
            print("  Uncertain (-1):", uncertain)
            print("  Missing:", missing)
            print("  Other values:", other)

print("\nLabel audit completed.")
