
import os
from pathlib import Path

from torch.utils.data import DataLoader
from data.dataset import ChestXrayDataset


# Dataset root directories are supplied through environment variables.
DATA_ROOTS = {
    "MIMIC": os.getenv("MIMIC_DATA_DIR"),
    "NHI": os.getenv("NHI_DATA_DIR"),
}


def get_dataset_config(dataset_name):
    dataset_name = dataset_name.upper()

    if dataset_name not in DATA_ROOTS:
        raise ValueError("Dataset must be MIMIC or NHI")

    root_value = DATA_ROOTS[dataset_name]

    if not root_value:
        raise EnvironmentError(
            f"Set the {dataset_name}_DATA_DIR environment variable "
            "to your dataset directory."
        )

    root = Path(root_value)

    return {
        "train_excel": root / "training_ready" / "train.xlsx",
        "val_excel": root / "training_ready" / "validation.xlsx",
        "test_excel": root / "training_ready" / "test.xlsx",
        "image_dir": root / "top3_plus_no_finding_images",
    }


BATCH_SIZE = 8
NUM_WORKERS = 0


def create_dataloaders(dataset_name):
    dataset_name = dataset_name.upper()
    config = get_dataset_config(dataset_name)

    # Verify that the required files and image directory exist.
    for key in ["train_excel", "val_excel", "test_excel", "image_dir"]:
        if not config[key].exists():
            raise FileNotFoundError(
                f"Required {key} does not exist: {config[key]}"
            )

    # 1. Training dataset
    train_dataset = ChestXrayDataset(
        excel_path=config["train_excel"],
        image_dir=config["image_dir"],
        dataset_name=dataset_name
    )

    # Use the training median for all three partitions.
    train_age_median = train_dataset.age_median

    # 2. Validation dataset
    val_dataset = ChestXrayDataset(
        excel_path=config["val_excel"],
        image_dir=config["image_dir"],
        dataset_name=dataset_name,
        age_median=train_age_median
    )

    # 3. Test dataset
    test_dataset = ChestXrayDataset(
        excel_path=config["test_excel"],
        image_dir=config["image_dir"],
        dataset_name=dataset_name,
        age_median=train_age_median
    )

    # 4. Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        drop_last=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        drop_last=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        drop_last=False
    )

    return {
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader
    }
