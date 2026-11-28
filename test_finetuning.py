
import torch

from models.multimodal_model import MultimodalModel


strategies = ["frozen", "partial", "full"]


def count_parameters(model):

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total, trainable


for strategy in strategies:

    print("\n" + "=" * 60)
    print("STRATEGY:", strategy.upper())
    print("=" * 60)

    model = MultimodalModel(
        pretrained=True,
        num_classes=4,
        finetune_strategy=strategy
    )

    model.train()

    total, trainable = count_parameters(model)

    print("Total parameters:", total)
    print("Trainable parameters:", trainable)
    print("Frozen parameters:", total - trainable)

    # Verify forward pass
    images = torch.randn(2, 3, 224, 224)
    demographics = torch.randn(2, 2)

    outputs = model(images, demographics)

    print("Output shape:", outputs.shape)

    assert outputs.shape == (2, 4)

    assert trainable > 0

    if strategy == "frozen":
        assert not any(
            p.requires_grad
            for p in model.image_encoder.parameters()
        )

    elif strategy == "partial":

        assert all(
            not p.requires_grad
            for p in model.image_encoder.features.denseblock1.parameters()
        )

        assert all(
            p.requires_grad
            for p in model.image_encoder.features.denseblock4.parameters()
        )

    elif strategy == "full":

        assert all(
            p.requires_grad
            for p in model.image_encoder.parameters()
        )

    print("Strategy verification passed.")


print("\nALL FINE-TUNING TESTS PASSED")
