
import torch

from models.multimodal_model import MultimodalModel


device = torch.device("cpu")

print("Initializing pretrained DenseNet121...")

model = MultimodalModel(
    pretrained=True,
    num_classes=4
).to(device)

model.eval()

# Dummy inputs
images = torch.randn(2, 3, 224, 224)

demographics = torch.randn(2, 2)

with torch.inference_mode():

    logits = model(images, demographics)

print("\nMODEL VERIFICATION")

print("Output shape:", logits.shape)

print(
    "All outputs finite:",
    torch.isfinite(logits).all().item()
)

print(
    "Total parameters:",
    sum(p.numel() for p in model.parameters())
)

assert logits.shape == (2, 4)

assert torch.isfinite(logits).all()

print("\nPRETRAINED MODEL TEST PASSED")
