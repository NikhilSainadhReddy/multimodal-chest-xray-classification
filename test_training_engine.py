
import torch
import torch.nn as nn

from models.multimodal_model import MultimodalModel
from models.losses import get_loss_function
from training.optimizer import create_optimizer
from training.engine import train_one_epoch
from data.loaders import create_dataloaders


# CPU testing
device = torch.device("cpu")

# Load MIMIC training data
loaders = create_dataloaders("MIMIC")

train_loader = loaders["train_loader"]

# Initialize model
model = MultimodalModel(
    pretrained=False,
    num_classes=4
).to(device)

# Initialize standard BCE loss
criterion = get_loss_function(
    loss_type="bce",
    train_excel=r"D:\output\mimic\training_ready\train.xlsx",
    device=device
)

# Initialize optimizer
optimizer = create_optimizer(model)

# Save initial parameter values
initial_parameters = [
    parameter.detach().clone()
    for parameter in model.parameters()
]

print("\nStarting one-batch training test...")

# Train using only one batch
results = train_one_epoch(
    model=model,
    train_loader=train_loader,
    criterion=criterion,
    optimizer=optimizer,
    device=device,
    max_batches=1
)

print("\nTRAINING RESULTS")
print("Processed batches:", results["batches"])
print("Processed samples:", results["samples"])
print("Average training loss:", results["loss"])

# Verify that parameters changed
parameters_updated = any(
    not torch.equal(initial, current.detach())
    for initial, current in zip(
        initial_parameters,
        model.parameters()
    )
)

print("\nParameter update verified:", parameters_updated)

assert results["batches"] == 1
assert results["samples"] == 8
assert torch.isfinite(torch.tensor(results["loss"]))
assert parameters_updated

print("\nTRAINING ENGINE TEST PASSED")
