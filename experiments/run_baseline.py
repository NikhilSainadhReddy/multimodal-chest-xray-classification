
import argparse
import csv
import json
from pathlib import Path

import torch

from data.loaders import create_dataloaders, get_dataset_config
from models.multimodal_model import MultimodalModel
from models.losses import get_loss_function
from models.metrics import print_metrics
from training.optimizer import create_optimizer
from training.train import train_model
from training.evaluate import evaluate_model


# --------------------------------------------------
# Utility: save JSON-compatible results
# --------------------------------------------------

def save_json(data, path):

    def convert(value):
        if isinstance(value, dict):
            return {
                str(k): convert(v)
                for k, v in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [convert(v) for v in value]

        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()

        if hasattr(value, "item"):
            return value.item()

        return value

    with open(path, "w", encoding="utf-8") as file:
        json.dump(convert(data), file, indent=4, allow_nan=True)


# --------------------------------------------------
# Utility: save training history
# --------------------------------------------------

def save_history(history, path):

    if not history:
        return

    with open(path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)


# --------------------------------------------------
# Main baseline experiment
# --------------------------------------------------

def run_baseline(
    dataset_name,
    epochs=10,
    loss_type="bce",
    finetune_strategy="frozen",
    smoke_test=False
):

    dataset_name = dataset_name.upper()

    # Retrieve dataset paths from environment configuration.
    config = get_dataset_config(dataset_name)

    print("\n" + "=" * 65)
    print(f"BASELINE EXPERIMENT: {dataset_name}")
    print("=" * 65)

    # Device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Experiment directory
    experiment_dir = (
        Path("experiments")
        / "results"
        / dataset_name
        / finetune_strategy
        / loss_type
    )
    experiment_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = experiment_dir / "best_model.pth"

    # Load data
    loaders = create_dataloaders(dataset_name)

    # Initialize model
    model = MultimodalModel(
        pretrained=True,
        num_classes=4,
        finetune_strategy=finetune_strategy
    ).to(device)

    # Initialize loss
    criterion = get_loss_function(
        loss_type=loss_type,
        train_excel=config["train_excel"],
        device=device
    )

    # Initialize optimizer
    optimizer = create_optimizer(model)

    # Smoke-test limits
    if smoke_test:
        train_max_batches = 1
        val_max_batches = 5
        test_max_batches = 5
        epochs = 2
    else:
        train_max_batches = None
        val_max_batches = None
        test_max_batches = None

    # Training
    training_results = train_model(
        model=model,
        train_loader=loaders["train_loader"],
        val_loader=loaders["val_loader"],
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=epochs,
        checkpoint_path=str(checkpoint_path),
        train_max_batches=train_max_batches,
        val_max_batches=val_max_batches
    )

    # Save training history
    save_history(
        training_results["history"],
        experiment_dir / "training_history.csv"
    )

    save_json(
        training_results,
        experiment_dir / "training_results.json"
    )

    # Load best checkpoint
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    print("\nBest checkpoint loaded.")
    print("Best epoch:", checkpoint["epoch"])
    print("Best validation loss:", checkpoint["best_val_loss"])

    # Final test evaluation
    print("\n" + "=" * 65)
    print("HELD-OUT TEST EVALUATION")
    print("=" * 65)

    test_results = evaluate_model(
        model=model,
        val_loader=loaders["test_loader"],
        criterion=criterion,
        device=device,
        max_batches=test_max_batches
    )

    print("\nTest loss:", test_results["loss"])

    print("\nTest metrics:")
    print_metrics(test_results["metrics"])

    # Save test results
    save_json(
        {
            "dataset": dataset_name,
            "best_epoch": checkpoint["epoch"],
            "best_validation_loss": checkpoint["best_val_loss"],
            "test_loss": test_results["loss"],
            "test_metrics": test_results["metrics"]
        },
        experiment_dir / "test_results.json"
    )

    print("\n" + "=" * 65)
    print("BASELINE EXPERIMENT COMPLETED")
    print("=" * 65)

    print("Dataset:", dataset_name)
    print("Best epoch:", checkpoint["epoch"])
    print("Best validation loss:", checkpoint["best_val_loss"])
    print("Test loss:", test_results["loss"])
    print("Results directory:", experiment_dir)

    return test_results


# --------------------------------------------------
# Command-line interface
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run a multimodal chest X-ray baseline experiment."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        choices=["MIMIC", "NHI"],
        required=True
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--loss",
        type=str,
        choices=["bce", "weighted_bce"],
        default="weighted_bce"
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    parser.add_argument(
        "--finetune",
        type=str,
        choices=["frozen", "partial", "full"],
        default="frozen"
    )

    args = parser.parse_args()

    run_baseline(
        dataset_name=args.dataset,
        epochs=args.epochs,
        loss_type=args.loss,
        finetune_strategy=args.finetune,
        smoke_test=args.smoke_test
    )
