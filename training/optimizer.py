
import torch


def create_optimizer(
    model,
    image_lr=0.0001,
    other_lr=0.001,
    weight_decay=0.0001
):

    # Separate image encoder parameters
    image_parameters = [
        p for p in model.image_encoder.parameters()
        if p.requires_grad
    ]

    # All trainable parameters outside image encoder
    other_parameters = [
        p for name, p in model.named_parameters()
        if p.requires_grad
        and not name.startswith("image_encoder.")
    ]

    parameter_groups = []

    if image_parameters:
        parameter_groups.append({
            "params": image_parameters,
            "lr": image_lr
        })

    if other_parameters:
        parameter_groups.append({
            "params": other_parameters,
            "lr": other_lr
        })

    optimizer = torch.optim.Adam(
        parameter_groups,
        weight_decay=weight_decay
    )

    print("\nOptimizer initialized")

    print("Image encoder trainable parameters:",
          sum(p.numel() for p in image_parameters))

    print("Other trainable parameters:",
          sum(p.numel() for p in other_parameters))

    print("Image encoder learning rate:", image_lr)
    print("Other layers learning rate:", other_lr)

    return optimizer
