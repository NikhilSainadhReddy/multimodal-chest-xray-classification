
import pandas as pd
from pathlib import Path

DATASETS = {
    "MIMIC": {
        "input": Path(r"D:\output\mimic\final_splits"),
        "output": Path(r"D:\output\mimic\training_ready")
    },
    "NHI": {
        "input": Path(r"D:\output\nhi\final_splits"),
        "output": Path(r"D:\output\nhi\training_ready")
    }
}

SPLITS = ["train", "validation", "test"]

LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Pneumonia",
    "No Finding"
]

for dataset_name, config in DATASETS.items():

    print("\n" + "=" * 70)
    print(f"{dataset_name}: CREATING TRAINING-READY DATA")
    print("=" * 70)

    config["output"].mkdir(parents=True, exist_ok=True)

    for split in SPLITS:

        input_path = config["input"] / f"{split}.xlsx"
        output_path = config["output"] / f"{split}.xlsx"

        df = pd.read_excel(input_path)

        print(f"\n{split.upper()}")
        print("Original records:", len(df))

        # Check that labels contain only expected values
        for label in LABELS:

            invalid = df[label].dropna().loc[
                ~df[label].dropna().isin([-1, 0, 1])
            ]

            if not invalid.empty:
                raise ValueError(
                    f"Unexpected values in {dataset_name}, "
                    f"{split}, {label}: {invalid.unique()}"
                )

        # Convert missing and uncertain values to negative
        df[LABELS] = df[LABELS].fillna(0).replace(-1, 0)

        # Ensure labels are integer binary values
        df[LABELS] = df[LABELS].astype("int8")

        # Verify conversion
        print("\nFinal label distribution:")

        for label in LABELS:

            positive = (df[label] == 1).sum()
            negative = (df[label] == 0).sum()

            print(
                f"{label}: Positive={positive}, "
                f"Negative={negative}"
            )

        # Confirm there are no missing labels
        assert df[LABELS].isna().sum().sum() == 0

        # Confirm labels are binary
        assert set(df[LABELS].stack().unique()).issubset({0, 1})

        df.to_excel(output_path, index=False)

        print("\nSaved:", output_path)

print("\nAll training-ready datasets created successfully.")
