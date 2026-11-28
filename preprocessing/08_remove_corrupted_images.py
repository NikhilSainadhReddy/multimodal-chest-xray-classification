
import pandas as pd
from pathlib import Path
from PIL import Image

DATASETS = {
    "MIMIC": {
        "input": Path(r"D:\output\mimic\splits"),
        "output": Path(r"D:\output\mimic\clean_splits")
    },
    "NHI": {
        "input": Path(r"D:\output\nhi\splits"),
        "output": Path(r"D:\output\nhi\clean_splits")
    }
}

SPLITS = ["train", "validation", "test"]


def is_valid_image(image_path):
    try:
        with Image.open(image_path) as img:
            img.load()
        return True
    except Exception:
        return False


for name, config in DATASETS.items():

    print("\n" + "=" * 65)
    print(f"{name}: CORRUPTED IMAGE CLEANING")
    print("=" * 65)

    config["output"].mkdir(parents=True, exist_ok=True)

    total_before = 0
    total_after = 0
    corrupted_records = []

    for split in SPLITS:

        input_file = config["input"] / f"{split}.xlsx"
        output_file = config["output"] / f"{split}.xlsx"

        df = pd.read_excel(input_file)
        total_before += len(df)

        valid_mask = df["source_image_path"].apply(
            is_valid_image
        )

        clean_df = df[valid_mask].copy()
        removed_df = df[~valid_mask].copy()

        total_after += len(clean_df)

        for _, row in removed_df.iterrows():
            corrupted_records.append({
                "split": split,
                "image_path": row["source_image_path"]
            })

        clean_df.to_excel(output_file, index=False)

        print(f"\n{split.upper()}")
        print("Original records:", len(df))
        print("Valid records:", len(clean_df))
        print("Removed records:", len(removed_df))

    print("\nFINAL SUMMARY")
    print("Records before cleaning:", total_before)
    print("Records after cleaning:", total_after)
    print("Total removed:", total_before - total_after)

    # Save a record of removed images
    log_file = config["output"] / "corrupted_images_log.csv"

    pd.DataFrame(
        corrupted_records,
        columns=["split", "image_path"]
    ).to_csv(log_file, index=False)

    print("Corrupted image log:", log_file)
    print("Clean splits saved to:", config["output"])

print("\nImage cleaning completed.")
