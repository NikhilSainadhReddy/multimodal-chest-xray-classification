
import json
from pathlib import Path

import numpy as np
import torch

from data.loaders import create_dataloaders, get_dataset_config
from models.multimodal_model import MultimodalModel
from models.losses import get_loss_function
from models.metrics import print_metrics
from training.evaluate import evaluate_model


DATASET = "NHI"

LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Pneumonia",
    "No Finding"
]


def make_json_safe(value):

    if isinstance(value, dict):
        return {
            str(k): make_json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, list):
        return [make_json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    return value


def evaluate_calibrated_test():

    dataset = DATASET.upper()

    # Retrieve dataset paths from environment configuration.
    config = get_dataset_config(dataset)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    experiment_dir = (
        Path("experiments")
        / "results"
        / dataset
        / "full"
        / "bce"
    )

    print("Dataset:", dataset)
    print("Device:", device)

    # Load validation-selected thresholds
    threshold_path = (
        experiment_dir / "validation_thresholds.json"
    )

    if not threshold_path.is_file():
        raise FileNotFoundError(
            f"Validation thresholds not found: {threshold_path}"
        )

    with open(threshold_path, "r", encoding="utf-8") as file:
        threshold_results = json.load(file)

    thresholds = np.array(
        [
            threshold_results[label]["threshold"]
            for label in LABELS
        ],
        dtype=np.float32
    )

    print("\nThresholds selected on validation data:")

    for label, threshold in zip(LABELS, thresholds):
        print(f"{label}: {threshold:.6f}")

    # Load datasets
    loaders = create_dataloaders(dataset)

    # Initialize matching model
    model = MultimodalModel(
        pretrained=True,
        num_classes=4,
        finetune_strategy="full"
    ).to(device)

    checkpoint_path = experiment_dir / "best_model.pth"

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    print("\nBest checkpoint loaded.")
    print("Best epoch:", checkpoint["epoch"])

    # Same loss configuration as B3
    criterion = get_loss_function(
        loss_type="bce",
        train_excel=config["train_excel"],
        device=device
    )

    # Evaluate complete held-out test set
    test_results = evaluate_model(
        model=model,
        val_loader=loaders["test_loader"],
        criterion=criterion,
        device=device,
        threshold=thresholds
    )

    print("\n" + "=" * 65)
    print("CALIBRATED TEST RESULTS")
    print("=" * 65)

    print("Test samples:", test_results["samples"])
    print("Test loss:", test_results["loss"])

    print("\nPer-label metrics:")
    print_metrics(test_results["metrics"])

    # Save calibrated test results separately
    output = {
        "dataset": dataset,
        "experiment": "full_bce",
        "best_epoch": checkpoint["epoch"],
        "threshold_source": "validation",
        "thresholds": {
            label: float(threshold)
            for label, threshold in zip(LABELS, thresholds)
        },
        "test_samples": test_results["samples"],
        "test_loss": test_results["loss"],
        "test_metrics": test_results["metrics"]
    }

    output_path = (
        experiment_dir / "calibrated_test_results.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            make_json_safe(output),
            file,
            indent=4,
            allow_nan=True
        )

    print("\n" + "=" * 65)
    print("CALIBRATED TEST EVALUATION COMPLETED")
    print("=" * 65)

    print("Saved:", output_path)


if __name__ == "__main__":
    evaluate_calibrated_test()
