
import pandas as pd
import torch

from pathlib import Path
from PIL import Image
from PIL import ImageOps
from torchvision import transforms

# Clean training split locations
DATASETS = {
    "MIMIC": Path(
        r"D:\output\mimic\clean_splits\train.xlsx"
    ),
    "NHI": Path(
        r"D:\output\nhi\clean_splits\train.xlsx"
    )
}

# Image preprocessing transformations
image_transform = transforms.Compose([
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

for name, file_path in DATASETS.items():

    print("\n" + "=" * 60)
    print(f"{name}: IMAGE PREPROCESSING TEST")
    print("=" * 60)

    df = pd.read_excel(file_path)

    # Select one image for testing
    image_path = df.iloc[0]["source_image_path"]

    # Open and convert to RGB
    with Image.open(image_path) as img:
        original_size = img.size
        original_mode = img.mode

        image = img.convert("RGB")

    # Apply transformations
    image_tensor = image_transform(image)

    print("Image path:", image_path)
    print("Original image size:", original_size)
    print("Original image mode:", original_mode)
    print("Converted image mode:", image.mode)
    print("Tensor shape:", image_tensor.shape)
    print("Tensor data type:", image_tensor.dtype)
    print("Tensor minimum:", image_tensor.min().item())
    print("Tensor maximum:", image_tensor.max().item())

    # Verify expected tensor shape
    assert image_tensor.shape == (3, 224, 224)
    assert image_tensor.dtype == torch.float32

    print("Preprocessing test: PASSED")

print("\nAll image preprocessing tests completed.")
