
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    precision_recall_curve,
    roc_auc_score,
    average_precision_score
)

from data.loaders import create_dataloaders
from models.multimodal_model import MultimodalModel


LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Pneumonia",
    "No Finding"
]


def calibrate_thresholds(dataset_name="NHI"):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    experiment_dir = (
        Path("experiments")
        / "results"
        / dataset_name
        / "full"
        / "bce"
    )

    checkpoint_path = experiment_dir / "best_model.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    # Load data
    loaders = create_dataloaders(dataset_name)

    # Initialize matching model architecture
    model = MultimodalModel(
        pretrained=True,
        num_classes=4,
        finetune_strategy="full"
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Best checkpoint loaded.")
    print("Best epoch:", checkpoint["epoch"])

    all_targets = []
    all_probabilities = []

    # Collect complete validation predictions
    with torch.inference_mode():

        for batch in loaders["val_loader"]:

            images = batch["image"].to(device)
            demographics = batch["demographics"].to(device)
            labels = batch["labels"].to(device)

            logits = model(images, demographics)

            probabilities = torch.sigmoid(logits)

            all_targets.append(labels.cpu().numpy())
            all_probabilities.append(
                probabilities.cpu().numpy()
            )

    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probabilities, axis=0)

    results = {}

    print("\n" + "=" * 70)
    print("VALIDATION THRESHOLD CALIBRATION")
    print("=" * 70)

    for index, label in enumerate(LABELS):

        true = y_true[:, index].astype(int)
        prob = y_prob[:, index]

        if len(np.unique(true)) != 2:
            raise ValueError(
                f"{label} does not contain both classes in validation data."
            )

        # Precision-recall curve
        precision, recall, thresholds = (
            precision_recall_curve(true, prob)
        )

        # Calculate F1 for each available threshold
        f1_scores = (
            2 * precision[:-1] * recall[:-1]
            / (precision[:-1] + recall[:-1] + 1e-12)
        )

        best_f1 = np.max(f1_scores)

        # If multiple thresholds have the same F1,
        # select the highest threshold.
        best_indices = np.flatnonzero(
            np.isclose(f1_scores, best_f1)
        )

        best_index = best_indices[-1]

        best_threshold = float(thresholds[best_index])

        # Predictions at selected threshold
        predictions = (
            prob >= best_threshold
        ).astype(int)

        tp = int(np.sum((true == 1) & (predictions == 1)))
        tn = int(np.sum((true == 0) & (predictions == 0)))
        fp = int(np.sum((true == 0) & (predictions == 1)))
        fn = int(np.sum((true == 1) & (predictions == 0)))

        selected_precision = (
            tp / (tp + fp) if tp + fp else 0.0
        )

        selected_recall = (
            tp / (tp + fn) if tp + fn else 0.0
        )

        specificity = (
            tn / (tn + fp) if tn + fp else 0.0
        )

        auroc = roc_auc_score(true, prob)
        auprc = average_precision_score(true, prob)

        results[label] = {
            "threshold": best_threshold,
            "validation_f1": float(best_f1),
            "precision": float(selected_precision),
            "sensitivity": float(selected_recall),
            "specificity": float(specificity),
            "AUROC": float(auroc),
            "AUPRC": float(auprc)
        }

        print(f"\n{label}")
        print("-" * 50)
        print(f"Selected threshold: {best_threshold:.6f}")
        print(f"Validation F1:      {best_f1:.4f}")
        print(f"Precision:          {selected_precision:.4f}")
        print(f"Sensitivity:        {selected_recall:.4f}")
        print(f"Specificity:        {specificity:.4f}")
        print(f"AUROC:              {auroc:.4f}")
        print(f"AUPRC:              {auprc:.4f}")

    # Save thresholds
    output_path = (
        experiment_dir / "validation_thresholds.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\n" + "=" * 70)
    print("CALIBRATION COMPLETED")
    print("=" * 70)

    print("Validation samples:", len(y_true))
    print("Threshold file:", output_path)

    return results


if __name__ == "__main__":
    calibrate_thresholds("NHI")
