
import pandas as pd
import torch

from pathlib import Path
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms


LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Pneumonia",
    "No Finding"
]


class ChestXrayDataset(Dataset):

    def __init__(
        self,
        excel_path,
        image_dir,
        dataset_name,
        age_median=None
    ):

        self.excel_path = Path(excel_path)
        self.image_dir = Path(image_dir)
        self.dataset_name = dataset_name.upper()

        if self.dataset_name not in ["MIMIC", "NHI"]:
            raise ValueError(
                "dataset_name must be either MIMIC or NHI"
            )

        # Load metadata
        self.df = pd.read_excel(self.excel_path)

        # Dataset-specific column names
        if self.dataset_name == "MIMIC":
            self.image_column = "dicom_id"
            self.age_column = "anchor_age"
            self.gender_column = "gender"
            self.image_extension = ".jpg"

        else:
            self.image_column = "Image Index"
            self.age_column = "Patient Age"
            self.gender_column = "Patient Gender"
            self.image_extension = ".png"

        # Check required columns
        required_columns = [
            self.image_column,
            self.age_column,
            self.gender_column,
            *LABELS
        ]

        missing_columns = [
            col for col in required_columns
            if col not in self.df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns in {self.dataset_name}: "
                f"{missing_columns}"
            )

        # Construct image paths
        if self.dataset_name == "MIMIC":

            image_names = (
                self.df[self.image_column]
                .astype(str)
                .str.strip()
                + ".jpg"
            )

        else:

            image_names = (
                self.df[self.image_column]
                .astype(str)
                .str.strip()
            )

        self.image_paths = [
            self.image_dir / name
            for name in image_names
        ]

        # Check image availability
        missing_images = [
            str(path)
            for path in self.image_paths
            if not path.is_file()
        ]

        if missing_images:
            raise FileNotFoundError(
                f"{len(missing_images)} images missing in "
                f"{self.dataset_name}.\n"
                f"First missing image: {missing_images[0]}"
            )

        # Prepare age
        ages = pd.to_numeric(
            self.df[self.age_column],
            errors="coerce"
        )

        # Calculate median only when not supplied.
        # For validation/test, pass the training median.
        if age_median is None:

            if ages.notna().sum() == 0:
                raise ValueError(
                    f"No valid ages found in {self.dataset_name}"
                )

            self.age_median = float(ages.median())

        else:
            self.age_median = float(age_median)

        ages = ages.fillna(self.age_median)

        # Normalize age
        self.ages = ages.to_numpy(dtype="float32") / 100.0

        # Prepare gender
        genders = (
            self.df[self.gender_column]
            .astype("string")
            .str.strip()
            .str.upper()
        )

        gender_map = {
            "F": 0.0,
            "FEMALE": 0.0,
            "M": 1.0,
            "MALE": 1.0
        }

        self.genders = (
            genders.map(gender_map)
            .fillna(0.5)
            .to_numpy(dtype="float32")
        )

        # Combine age and gender
        self.demographics = torch.tensor(
            list(zip(self.ages, self.genders)),
            dtype=torch.float32
        )

        # Prepare four binary labels
        label_values = self.df[LABELS]

        if label_values.isna().any().any():
            raise ValueError(
                "Missing labels detected. Use training-ready files."
            )

        if not label_values.isin([0, 1]).all().all():
            raise ValueError(
                "Labels must contain only 0 and 1."
            )

        self.labels = torch.tensor(
            label_values.to_numpy(dtype="float32"),
            dtype=torch.float32
        )

        # Image preprocessing
        self.transform = transforms.Compose([

            transforms.Lambda(
                lambda img: ImageOps.pad(
                    img,
                    (224, 224),
                    method=Image.Resampling.BICUBIC,
                    color=(0, 0, 0)
                )
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        print(f"\n{self.dataset_name} Dataset initialized")
        print("Records:", len(self.df))
        print("Age median used:", self.age_median)
        print("Missing ages imputed:", ages.isna().sum())
        print("Unknown genders encoded as 0.5:",
              (self.genders == 0.5).sum())

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        # Load chest X-ray
        image_path = self.image_paths[index]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        image = self.transform(image)

        # Get demographics
        demographics = self.demographics[index]

        # Get four labels
        labels = self.labels[index]

        return {
            "image": image,
            "demographics": demographics,
            "labels": labels
        }
