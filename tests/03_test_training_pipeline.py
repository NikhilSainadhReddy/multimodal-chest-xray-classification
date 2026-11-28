
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from data.dataset import ChestXrayDataset
from models.multimodal_model import MultimodalModel


DATASETS = {
    "MIMIC": r"D:\output\mimic\clean_splits\train.xlsx",
    "NHI": r"D:\output\nhi\clean_splits\train.xlsx"
}

# Basic loss function for pipeline testing
criterion = nn.BCEWithLogitsLoss()

for name, file_path in DATASETS.items():

    print("\n" + "=" * 60)
    print(f"{name}: TRAINING PIPELINE TEST")
    print("=" * 60)

    # 1. Load actual dataset
    dataset = ChestXrayDataset(
        excel_path=file_path,
        dataset_name=name
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0
    )

    batch = next(iter(loader))

    images = batch["image"]
    demographics = batch["demographics"]
    labels = batch["labels"]

    # 2. Initialize model
    model = MultimodalModel(
        num_classes=4,
        pretrained=False
    )

    model.train()

    # 3. Forward pass
    logits = model(images, demographics)

    # 4. Calculate loss
    loss = criterion(logits, labels)

    # 5. Backpropagation test
    model.zero_grad()
    loss.backward()

    # Verify gradients exist
    gradients_available = any(
        parameter.grad is not None
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("Image batch:", images.shape)
    print("Demographic batch:", demographics.shape)
    print("Label batch:", labels.shape)
    print("Logits:", logits.shape)

    print("Loss:", loss.item())
    print("Gradients available:", gradients_available)

    assert logits.shape == (4, 4)
    assert torch.isfinite(loss)
    assert gradients_available

    print("\nTraining pipeline test: PASSED")

print("\nAll training pipeline tests completed.")
