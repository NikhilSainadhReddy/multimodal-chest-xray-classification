
import torch

from data.dataset import ChestXrayDataset


# File locations
MIMIC_TRAIN = r"D:\output\mimic\training_ready\train.xlsx"
MIMIC_IMAGES = r"D:\output\mimic\top3_plus_no_finding_images"

NHI_TRAIN = r"D:\output\nhi\training_ready\train.xlsx"
NHI_IMAGES = r"D:\output\nhi\top3_plus_no_finding_images"


# Initialize MIMIC training dataset
mimic_dataset = ChestXrayDataset(
    excel_path=MIMIC_TRAIN,
    image_dir=MIMIC_IMAGES,
    dataset_name="MIMIC"
)

# Initialize NHI training dataset
nhi_dataset = ChestXrayDataset(
    excel_path=NHI_TRAIN,
    image_dir=NHI_IMAGES,
    dataset_name="NHI"
)


# Inspect one sample from each dataset
for name, dataset in [
    ("MIMIC", mimic_dataset),
    ("NHI", nhi_dataset)
]:

    print("\n" + "=" * 50)
    print(name, "SAMPLE VERIFICATION")
    print("=" * 50)

    sample = dataset[0]

    print("Image shape:", sample["image"].shape)
    print("Demographics shape:", sample["demographics"].shape)
    print("Demographics:", sample["demographics"])
    print("Labels shape:", sample["labels"].shape)
    print("Labels:", sample["labels"])

    assert sample["image"].shape == (3, 224, 224)
    assert sample["demographics"].shape == (2,)
    assert sample["labels"].shape == (4,)

    assert torch.isfinite(sample["image"]).all()
    assert torch.isfinite(sample["demographics"]).all()

    print("\nSample verification PASSED")

print("\nBoth datasets tested successfully.")
