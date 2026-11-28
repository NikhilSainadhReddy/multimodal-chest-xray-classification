
import torch

from models.multimodal_model import MultimodalModel
from training.optimizer import create_optimizer


strategies = ["frozen", "partial", "full"]

for strategy in strategies:

    print("\n" + "=" * 60)
    print("TESTING:", strategy.upper())
    print("=" * 60)

    model = MultimodalModel(
        pretrained=True,
        num_classes=4,
        finetune_strategy=strategy
    )

    optimizer = create_optimizer(model)

    # Collect parameters registered with optimizer
    optimizer_parameters = []

    for group in optimizer.param_groups:
        optimizer_parameters.extend(group["params"])

    optimizer_ids = {
        id(parameter)
        for parameter in optimizer_parameters
    }

    trainable_ids = {
        id(parameter)
        for parameter in model.parameters()
        if parameter.requires_grad
    }

    # Every trainable parameter must be included
    assert optimizer_ids == trainable_ids

    # No frozen parameter should be included
    assert all(
        parameter.requires_grad
        for parameter in optimizer_parameters
    )

    print("Optimizer parameter verification passed.")

print("\nALL OPTIMIZER TESTS PASSED")
