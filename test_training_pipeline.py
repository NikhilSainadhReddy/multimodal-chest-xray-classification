
import torch
from pathlib import Path

from models.multimodal_model import MultimodalModel
from models.losses import get_loss_function
from training.optimizer import create_optimizer
from training.train import train_model
from data.loaders import create_dataloaders


device = torch.device("cpu")

# Load MIMIC data
loaders = create_dataloaders("MIMIC")

# Initialize model
model = MultimodalModel(
    pretrained=False,
    num_classes=4
).to(device)

# Initialize loss
criterion = get_loss_function(
    loss_type="bce",
    train_excel=r"D:\output\mimic\training_ready\train.xlsx",
    device=device
)

# Initialize optimizer
optimizer = create_optimizer(model)

# Run a small training test
results = train_model(
    model=model,
    train_loader=loaders["train_loader"],
    val_loader=loaders["val_loader"],
    criterion=criterion,
    optimizer=optimizer,
    device=device,
    epochs=2,
    checkpoint_path="experiments/test_best_model.pth",
    train_max_batches=1,
    val_max_batches=5
)

print("\n" + "=" * 60)
print("TRAINING PIPELINE VERIFICATION")
print("=" * 60)

print("Completed epochs:", len(results["history"]))
print("Best validation loss:", results["best_val_loss"])
print("Checkpoint:", results["checkpoint_path"])

# Verify checkpoint exists
checkpoint_path = Path(results["checkpoint_path"])

assert checkpoint_path.is_file()

# Load checkpoint
checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

print("\nCheckpoint verification:")
print("Saved epoch:", checkpoint["epoch"])
print("Saved validation loss:", checkpoint["best_val_loss"])
print("Model parameters saved:",
      len(checkpoint["model_state_dict"]))

assert len(results["history"]) == 2
assert checkpoint["epoch"] in [1, 2]
assert torch.isfinite(
    torch.tensor(results["best_val_loss"])
)

print("\nCOMPLETE TRAINING PIPELINE TEST PASSED")
