
import torch

from models.multimodal_model import MultimodalModel
from models.losses import get_loss_function
from training.optimizer import create_optimizer
from training.engine import train_one_epoch
from training.evaluate import evaluate_model
from data.loaders import create_dataloaders


device = torch.device("cpu")

# Load MIMIC data
loaders = create_dataloaders("MIMIC")

train_loader = loaders["train_loader"]
val_loader = loaders["val_loader"]

# Initialize model
model = MultimodalModel(
    pretrained=False,
    num_classes=4
).to(device)

# Loss function
criterion = get_loss_function(
    loss_type="bce",
    train_excel=r"D:\output\mimic\training_ready\train.xlsx",
    device=device
)

# Optimizer
optimizer = create_optimizer(model)

# Perform one training batch first
print("\nRunning one training batch...")

train_results = train_one_epoch(
    model=model,
    train_loader=train_loader,
    criterion=criterion,
    optimizer=optimizer,
    device=device,
    max_batches=1
)

print("Training loss:", train_results["loss"])

# Save parameters before validation
parameters_before = [
    parameter.detach().clone()
    for parameter in model.parameters()
]

# Run validation on five batches
print("\nRunning validation...")

val_results = evaluate_model(
    model=model,
    val_loader=val_loader,
    criterion=criterion,
    device=device,
    threshold=0.5,
    max_batches=5
)

print("\nVALIDATION RESULTS")
print("Processed batches:", val_results["batches"])
print("Processed samples:", val_results["samples"])
print("Validation loss:", val_results["loss"])

print("\nPrediction shape:",
      val_results["probabilities"].shape)

print("Target shape:",
      val_results["targets"].shape)

# Verify model parameters did not change
parameters_unchanged = all(
    torch.equal(before, after.detach())
    for before, after in zip(
        parameters_before,
        model.parameters()
    )
)

print("\nParameters unchanged during validation:",
      parameters_unchanged)

assert val_results["batches"] == 5
assert val_results["samples"] == 40
assert val_results["probabilities"].shape == (40, 4)
assert val_results["targets"].shape == (40, 4)
assert parameters_unchanged

print("\nVALIDATION ENGINE TEST PASSED")
