
import torch

from models.losses import (
    calculate_pos_weights,
    get_loss_function
)


CONFIG = {
    "MIMIC": r"D:\output\mimic\training_ready\train.xlsx",
    "NHI": r"D:\output\nhi\training_ready\train.xlsx"
}


for dataset_name, excel_path in CONFIG.items():

    print("\n" + "=" * 60)
    print(dataset_name, "LOSS FUNCTION TEST")
    print("=" * 60)

    # Calculate class weights
    weights = calculate_pos_weights(excel_path)

    print("\nPositive class weights:")
    print(weights)

    # Create both loss functions
    standard_loss = get_loss_function(
        "bce",
        excel_path
    )

    weighted_loss = get_loss_function(
        "weighted_bce",
        excel_path
    )

    # Dummy predictions and labels
    logits = torch.randn(8, 4)

    labels = torch.randint(
        0, 2, (8, 4)
    ).float()

    # Calculate losses
    loss_a = standard_loss(logits, labels)
    loss_b = weighted_loss(logits, labels)

    print("\nStandard BCE:", loss_a.item())
    print("Weighted BCE:", loss_b.item())

    # Verify
    assert weights.shape == (4,)
    assert torch.isfinite(weights).all()
    assert torch.isfinite(loss_a)
    assert torch.isfinite(loss_b)

    print("\nLoss verification PASSED")

print("\nAll loss functions tested successfully.")
