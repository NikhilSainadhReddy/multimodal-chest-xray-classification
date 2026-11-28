
import pandas as pd

from pathlib import Path
from PIL import Image

DATASETS = {
    "MIMIC": {
        "excel": Path(
            r"D:\output\mimic\mimic_top3_plus_no_finding_available.xlsx"
        ),
        "image_dir": Path(
            r"D:\output\mimic\top3_plus_no_finding_images"
        ),
        "image_id": "dicom_id",
        "extension": ".jpg",
        "append_extension": True
    },

    "NHI": {
        "excel": Path(
            r"D:\output\nhi\nhi_top3_plus_no_finding_available.xlsx"
        ),
        "image_dir": Path(
            r"D:\output\nhi\top3_plus_no_finding_images"
        ),
        "image_id": "Image Index",
        "extension": ".png",
        "append_extension": False
    }
}

for name, config in DATASETS.items():

    print("\n" + "=" * 65)
    print(f"{name}: SOURCE VALIDATION")
    print("=" * 65)

    df = pd.read_excel(config["excel"])

    image_id = config["image_id"]
    image_dir = config["image_dir"]

    assert image_dir.is_dir()

    # Construct paths using the correct filename convention
    if config["append_extension"]:
        df["image_path"] = df[image_id].astype(str).apply(
            lambda x: image_dir / f"{x.strip()}{config['extension']}"
        )
    else:
        df["image_path"] = df[image_id].astype(str).apply(
            lambda x: image_dir / x.strip()
        )

    print("Metadata records:", len(df))
    print("Duplicate identifiers:", df[image_id].duplicated().sum())

    # Check existence
    exists = df["image_path"].apply(Path.is_file)

    print("Matched images:", exists.sum())
    print("Missing images:", (~exists).sum())

    matched_df = df[exists].copy()

    # Check readability
    valid_indices = []
    corrupted_records = []

    for index, row in matched_df.iterrows():

        try:
            with Image.open(row["image_path"]) as img:
                img.load()

            valid_indices.append(index)

        except Exception as error:
            corrupted_records.append({
                "image_id": row[image_id],
                "image_path": str(row["image_path"]),
                "error": str(error)
            })

    valid_df = matched_df.loc[valid_indices].copy()
    missing_df = df[~exists].copy()

    print("Readable images:", len(valid_df))
    print("Corrupted images:", len(corrupted_records))

    # Save validation results
    output_dir = config["excel"].parent / "source_validation"
    output_dir.mkdir(parents=True, exist_ok=True)

    valid_df.to_excel(
        output_dir / f"{name.lower()}_validated.xlsx",
        index=False
    )

    missing_df.to_csv(
        output_dir / f"{name.lower()}_missing_images.csv",
        index=False
    )

    pd.DataFrame(corrupted_records).to_csv(
        output_dir / f"{name.lower()}_corrupted_images.csv",
        index=False
    )

    print("Validated metadata saved to:", output_dir)

print("\nAll source validation checks completed.")
