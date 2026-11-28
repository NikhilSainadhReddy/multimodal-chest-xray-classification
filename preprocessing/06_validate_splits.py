
import pandas as pd
from pathlib import Path

DATASETS = {
    "MIMIC": {
        "directory": Path(r"D:\output\mimic\splits"),
        "patient_column": "subject_id",
        "image_column": "dicom_id"
    },
    "NHI": {
        "directory": Path(r"D:\output\nhi\splits"),
        "patient_column": "Patient ID",
        "image_column": "Image Index"
    }
}

SPLITS = ["train", "validation", "test"]


for name, config in DATASETS.items():

    print("\n" + "=" * 65)
    print(f"{name}: SPLIT VALIDATION")
    print("=" * 65)

    frames = {}

    for split in SPLITS:
        file_path = config["directory"] / f"{split}.xlsx"
        frames[split] = pd.read_excel(file_path)

    # 1. Record counts
    for split, df in frames.items():
        print(f"{split}: {len(df)} records")

    # 2. Image path validation
    for split, df in frames.items():
        missing_paths = df["source_image_path"].isna().sum()

        existing_images = df["source_image_path"].apply(
            lambda p: Path(str(p)).is_file()
            if pd.notna(p) else False
        )

        print(f"\n{split.upper()} image validation")
        print("Missing path values:", missing_paths)
        print("Existing images:", existing_images.sum())
        print("Missing image files:", (~existing_images).sum())

    # 3. Patient overlap validation
    patient_sets = {
        split: set(df[config["patient_column"]])
        for split, df in frames.items()
    }

    print("\nPatient overlap:")
    for i, first in enumerate(SPLITS):
        for second in SPLITS[i + 1:]:
            overlap = patient_sets[first] & patient_sets[second]
            print(f"{first} vs {second}: {len(overlap)}")

    # 4. Image overlap validation
    image_sets = {
        split: set(df[config["image_column"]])
        for split, df in frames.items()
    }

    print("\nImage overlap:")
    for i, first in enumerate(SPLITS):
        for second in SPLITS[i + 1:]:
            overlap = image_sets[first] & image_sets[second]
            print(f"{first} vs {second}: {len(overlap)}")

    print("\nValidation completed for", name)

print("\nAll split validation checks completed.")
