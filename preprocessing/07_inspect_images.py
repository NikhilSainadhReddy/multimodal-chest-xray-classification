
import pandas as pd
from pathlib import Path
from PIL import Image
from collections import Counter

DATASETS = {
    "MIMIC": {
        "directory": Path(r"D:\output\mimic\splits"),
        "splits": ["train", "validation", "test"]
    },
    "NHI": {
        "directory": Path(r"D:\output\nhi\splits"),
        "splits": ["train", "validation", "test"]
    }
}

for name, config in DATASETS.items():

    print("\n" + "=" * 65)
    print(f"{name}: IMAGE INSPECTION")
    print("=" * 65)

    dimension_counts = Counter()
    mode_counts = Counter()
    format_counts = Counter()

    total_images = 0
    readable_images = 0
    corrupted_images = []

    for split in config["splits"]:

        file_path = config["directory"] / f"{split}.xlsx"
        df = pd.read_excel(file_path)

        print(f"\nInspecting {split}: {len(df)} images")

        for image_path in df["source_image_path"]:

            total_images += 1

            try:
                with Image.open(image_path) as img:

                    # Record original properties
                    dimension_counts[img.size] += 1
                    mode_counts[img.mode] += 1
                    format_counts[img.format] += 1

                    # Verify image can be decoded
                    img.load()

                    readable_images += 1

            except Exception as error:
                corrupted_images.append(
                    (str(image_path), str(error))
                )

    print("\nIMAGE INSPECTION RESULTS")
    print("Total images:", total_images)
    print("Readable images:", readable_images)
    print("Corrupted images:", len(corrupted_images))

    print("\nImage formats:")
    for fmt, count in format_counts.most_common():
        print(f"{fmt}: {count}")

    print("\nImage modes:")
    for mode, count in mode_counts.most_common():
        print(f"{mode}: {count}")

    print("\nMost common dimensions:")
    for dimension, count in dimension_counts.most_common(10):
        print(f"{dimension}: {count}")

    if corrupted_images:
        print("\nFirst 10 corrupted images:")
        for path, error in corrupted_images[:10]:
            print(path, error)

print("\nImage inspection completed.")
