
import torch

from models.multimodal_model import MultimodalModel
from training.optimizer import create_optimizer


# Initialize model
model = MultimodalModel(
    pretrained=False,
    num_classes=4
)

# Create optimizer
optimizer = create_optimizer(model)

print("=" * 60)
print("OPTIMIZER VERIFICATION")
print("=" * 60)

print("\nOptimizer:", type(optimizer).__name__)

print("\nParameter groups:")

for index, group in enumerate(optimizer.param_groups):

    parameter_count = sum(
        parameter.numel()
        for parameter in group["params"]
    )

    print(f"\nGroup {index + 1}")
    print("Learning rate:", group["lr"])
    print("Weight decay:", group["weight_decay"])
    print("Parameters:", parameter_count)

# Verify learning rates
assert optimizer.param_groups[0]["lr"] == 0.0001
assert optimizer.param_groups[1]["lr"] == 0.001

# Verify no parameters are missing or duplicated
all_optimizer_parameters = [
    parameter
    for group in optimizer.param_groups
    for parameter in group["params"]
]

assert len(all_optimizer_parameters) == len(
    list(model.parameters())
)

assert len(set(map(id, all_optimizer_parameters))) == len(
    all_optimizer_parameters
)

# Test one parameter update using synthetic gradients
optimizer.zero_grad()

for parameter in model.parameters():
    parameter.grad = torch.ones_like(parameter)

optimizer.step()

print("\nParameter update completed successfully.")
print("\nOPTIMIZER TEST PASSED")
