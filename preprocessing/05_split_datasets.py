
import pandas as pd
import numpy as np

from pathlib import Path

try:
    from iterstrat.ml_stratifiers import iterative_train_test_split
except ImportError:
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    def iterative_train_test_split(X, y, test_size, random_state=None):
        """Compatibility wrapper for iterstrat package versions."""
        splitter = MultilabelStratifiedShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=random_state
        )
        train_indices, test_indices = next(
            splitter.split(np.asarray(X), np.asarray(y, dtype=int))
        )
        return X[train_indices], y[train_indices], X[test_indices], y[test_indices]

LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Pneumonia",
    "No Finding"
]

DATASETS = {
    "MIMIC": {
        "input": r"D:\output\mimic\mimic_training_ready.xlsx",
        "output": r"D:\output\mimic\splits"
    },
    "NHI": {
        "input": r"D:\output\nhi\nhi_training_ready.xlsx",
        "output": r"D:\output\nhi\splits"
    }
}


def create_splits(df):
    # Extract multi-label targets
    y = df[LABELS].to_numpy(dtype=int)

    # Keep original row indices
    X = np.arange(len(df)).reshape(-1, 1)

    # First split: 70% training, 30% remaining
    X_train, y_train, X_remaining, y_remaining = (
        iterative_train_test_split(X, y, test_size=0.30, random_state=42)
    )

    # Second split: remaining 30% divided equally
    X_val, y_val, X_test, y_test = (
        iterative_train_test_split(
            X_remaining,
            y_remaining,
            test_size=0.50,
            random_state=42
        )
    )

    train_df = df.iloc[X_train.flatten()].copy()
    val_df = df.iloc[X_val.flatten()].copy()
    test_df = df.iloc[X_test.flatten()].copy()

    return train_df, val_df, test_df


for name, config in DATASETS.items():

    print("\n" + "=" * 60)
    print(f"{name} DATASET SPLITTING")
    print("=" * 60)

    df = pd.read_excel(config["input"])

    train_df, val_df, test_df = create_splits(df)

    output_dir = Path(config["output"])
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_excel(output_dir / "train.xlsx", index=False)
    val_df.to_excel(output_dir / "validation.xlsx", index=False)
    test_df.to_excel(output_dir / "test.xlsx", index=False)

    print("Original records:", len(df))
    print("Training records:", len(train_df))
    print("Validation records:", len(val_df))
    print("Testing records:", len(test_df))

    print("\nLabel distribution across splits:")

    for label in LABELS:
        print(f"\n{label}")
        print(
            "Train:",
            train_df[label].mean().round(4)
        )
        print(
            "Validation:",
            val_df[label].mean().round(4)
        )
        print(
            "Test:",
            test_df[label].mean().round(4)
        )

    print("\nSaved files to:", output_dir)

print("\nAll dataset splits completed.")
