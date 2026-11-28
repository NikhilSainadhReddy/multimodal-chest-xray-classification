
import pandas as pd
from pathlib import Path

DATASETS = {
    "MIMIC": {
        "folder": Path(r"D:\output\mimic\final_splits"),
        "patient_column": "subject_id",
        "image_column": "dicom_id"
    },
    "NHI": {
        "folder": Path(r"D:\output\nhi\final_splits"),
        "patient_column": "Patient ID",
        "image_column": "Image Index"
    }
}

SPLITS = ["train", "validation", "test"]

for name, config in DATASETS.items():

    print("\n" + "=" * 65)
    print(f"{name}: FINAL SPLIT VERIFICATION")
    print("=" * 65)

    data = {}

    for split in SPLITS:
        path = config["folder"] / f"{split}.xlsx"
        df = pd.read_excel(path)
        data[split] = df

        print(f"\n{split.upper()}")
        print("Rows:", len(df))
        print("Unique patients:",
              df[config["patient_column"]].nunique())
        print("Unique images:",
              df[config["image_column"]].nunique())

    # Check patient overlap
    patient_sets = {
        split: set(df[config["patient_column"]])
        for split, df in data.items()
    }

    # Check image overlap
    image_sets = {
        split: set(df[config["image_column"]])
        for split, df in data.items()
    }

    print("\nPatient overlap:")
    print("Train vs Validation:",
          len(patient_sets["train"] & patient_sets["validation"]))
    print("Train vs Test:",
          len(patient_sets["train"] & patient_sets["test"]))
    print("Validation vs Test:",
          len(patient_sets["validation"] & patient_sets["test"]))

    print("\nImage overlap:")
    print("Train vs Validation:",
          len(image_sets["train"] & image_sets["validation"]))
    print("Train vs Test:",
          len(image_sets["train"] & image_sets["test"]))
    print("Validation vs Test:",
          len(image_sets["validation"] & image_sets["test"]))

    # Check missing values in selected labels
    labels = [
        "Atelectasis",
        "Cardiomegaly",
        "Pneumonia",
        "No Finding"
    ]

    print("\nMissing label values:")
    for split, df in data.items():
        print(f"\n{split.upper()}")
        print(df[labels].isna().sum())

    print("\nVerification completed for", name)

print("\nAll split verification checks completed.")
