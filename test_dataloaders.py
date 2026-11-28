
import torch

from data.loaders import create_dataloaders


for dataset_name in ["MIMIC", "NHI"]:

    print("\n" + "=" * 65)
    print(f"{dataset_name}: DATALOADER VERIFICATION")
    print("=" * 65)

    loaders = create_dataloaders(dataset_name)

    train_loader = loaders["train_loader"]
    val_loader = loaders["val_loader"]
    test_loader = loaders["test_loader"]

    print("\nNumber of batches:")
    print("Training:", len(train_loader))
    print("Validation:", len(val_loader))
    print("Testing:", len(test_loader))

    # Inspect one training batch
    batch = next(iter(train_loader))

    images = batch["image"]
    demographics = batch["demographics"]
    labels = batch["labels"]

    print("\nFirst training batch:")
    print("Images:", images.shape)
    print("Demographics:", demographics.shape)
    print("Labels:", labels.shape)

    print("\nData types:")
    print("Images:", images.dtype)
    print("Demographics:", demographics.dtype)
    print("Labels:", labels.dtype)

    # Verify batch dimensions
    assert images.shape == (8, 3, 224, 224)
    assert demographics.shape == (8, 2)
    assert labels.shape == (8, 4)

    # Verify numerical values
    assert torch.isfinite(images).all()
    assert torch.isfinite(demographics).all()
    assert torch.isfinite(labels).all()

    assert labels.min() >= 0
    assert labels.max() <= 1

    print("\nDataLoader verification PASSED")

print("\nAll DataLoaders verified successfully.")
