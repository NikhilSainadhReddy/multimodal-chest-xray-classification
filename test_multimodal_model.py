
import torch
import torch.nn as nn

from models.multimodal_model import MultimodalModel
from data.loaders import create_dataloaders


# Use CPU for local architecture testing
device = torch.device("cpu")

# Load MIMIC training DataLoader
loaders = create_dataloaders("MIMIC")
train_loader = loaders["train_loader"]

# Get one real batch
batch = next(iter(train_loader))

images = batch["image"].to(device)
demographics = batch["demographics"].to(device)
labels = batch["labels"].to(device)

# Initialize model
model = MultimodalModel(
    pretrained=False,
    num_classes=4
).to(device)

print("\nMODEL INITIALIZED")
print("Device:", device)

# Count parameters
total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)

# Forward pass
model.train()

logits = model(images, demographics)

print("\nFORWARD PASS")
print("Input images:", images.shape)
print("Input demographics:", demographics.shape)
print("Model output:", logits.shape)

# Calculate temporary loss for pipeline testing
criterion = nn.BCEWithLogitsLoss()

loss = criterion(logits, labels)

print("\nLOSS")
print("BCE loss:", loss.item())

# Backward pass
loss.backward()

print("\nBACKWARD PASS")

gradient_exists = any(
    parameter.grad is not None
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("Gradients calculated:", gradient_exists)

assert logits.shape == (8, 4)
assert torch.isfinite(logits).all()
assert torch.isfinite(loss)
assert gradient_exists

print("\nMULTIMODAL MODEL TEST PASSED")
