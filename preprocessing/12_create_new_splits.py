
import pandas as pd
import numpy as np

from pathlib import Path

from iterstrat.ml_stratifiers import (
    MultilabelStratifiedShuffleSplit
)

LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Pneumonia",
    "No Finding"
]

DATASETS = {
    "MIMIC": {
        "input": Path(
            r"D:\output\mimic\source_validation\mimic_validated.xlsx"
        ),
        "output": Path(
            r"D:\output\mimic\final_splits"
        ),
        "patient_column": "subject_id"
    },

    "NHI": {
        "input": Path(
            r"D:\output\nhi\source_validation\nhi_validated.xlsx"
        ),
        "output": Path(
            r"D:\output\nhi\final_splits"
        ),
        "patient_column": "Patient ID"
    }
}


def multilabel_split(X, y, test_size, random_state=42):

    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state
    )

    train_indices, test_indices = next(
        splitter.split(X, y)
    )

    return (
        X[train_indices],
        X[test_indices]
    )


def create_splits(df):

    # Temporary indicators used ONLY for stratification.
    # Original labels, including NaN, remain unchanged.
    y = df[LABELS].eq(1).astype(int).to_numpy()

    indices = np.arange(len(df))

    # First: 70% training, 30% remaining
    train_indices, remaining_indices = multilabel_split(
        indices.reshape(-1, 1),
        y,
        test_size=0.30
    )

    # Extract temporary targets for remaining records
    remaining_y = y[remaining_indices.flatten()]

    # Second: divide remaining 30% equally
    val_indices, test_indices = multilabel_split(
        remaining_indices,
        remaining_y,
        test_size=0.50
    )

    train_df = df.iloc[train_indices.flatten()].copy()
    val_df = df.iloc[val_indices.flatten()].copy()
    test_df = df.iloc[test_indices.flatten()].copy()

    return train_df, val_df, test_df


for name, config in DATASETS.items():

    print("\n" + "=" * 65)
    print(f"{name}: FINAL DATASET SPLITTING")
    print("=" * 65)

    df = pd.read_excel(config["input"])

    print("Validated records:", len(df))

    # Ensure one record per patient before splitting
    patient_column = config["patient_column"]

    print(
        "Unique patients:",
        df[patient_column].nunique()
    )

    if df[patient_column].duplicated().any():
        raise ValueError(
            f"Duplicate patients detected in {name}. "
            "Resolve patient grouping before splitting."
        )

    train_df, val_df, test_df = create_splits(df)

    config["output"].mkdir(
        parents=True,
        exist_ok=True
    )

    train_df.to_excel(
        config["output"] / "train.xlsx",
        index=False
    )

    val_df.to_excel(
        config["output"] / "validation.xlsx",
        index=False
    )

    test_df.to_excel(
        config["output"] / "test.xlsx",
        index=False
    )

    print("\nSplit sizes:")
    print("Training:", len(train_df))
    print("Validation:", len(val_df))
    print("Testing:", len(test_df))

    print("\nPositive label percentages:")

    for label in LABELS:

        print(f"\n{label}")

        for split_name, split_df in [
            ("Train", train_df),
            ("Validation", val_df),
            ("Test", test_df)
        ]:

            positive_percentage = (
                split_df[label].eq(1).mean() * 100
            )

            print(
                f"{split_name}: "
                f"{positive_percentage:.2f}%"
            )

    print("\nSaved to:", config["output"])


print("\nAll final dataset splits created.")
