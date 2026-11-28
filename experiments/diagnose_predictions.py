
import numpy as np
import torch

from data.loaders import create_dataloaders
from models.multimodal_model import MultimodalModel


LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Pneumonia",
    "No Finding"
]


def diagnose_predictions(dataset_name="MIMIC", max_batches=20):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Load dataset
    loaders = create_dataloaders(dataset_name)

    # Initialize architecture
    model = MultimodalModel(
        pretrained=False,
        num_classes=4
    ).to(device)

    # Load previously saved smoke-test checkpoint
    checkpoint_path = (
        f"experiments/results/{dataset_name}/best_model.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    print("Checkpoint loaded.")
    print("Checkpoint epoch:", checkpoint["epoch"])

    # Use validation data, not test data
    val_loader = loaders["val_loader"]

    model.eval()

    all_targets = []
    all_probabilities = []

    with torch.inference_mode():

        for batch_index, batch in enumerate(val_loader):

            if batch_index >= max_batches:
                break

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

    y_pred = (y_prob >= 0.5).astype(int)

    print("\n" + "=" * 65)
    print("PREDICTION DIAGNOSTICS")
    print("=" * 65)

    print("Samples evaluated:", len(y_true))

    for i, label in enumerate(LABELS):

        true = y_true[:, i]
        prob = y_prob[:, i]
        pred = y_pred[:, i]

        print("\n" + "-" * 65)
        print(label)
        print("-" * 65)

        print("Actual positive:", int(true.sum()))
        print("Actual negative:", int(len(true) - true.sum()))

        print("Predicted positive:", int(pred.sum()))
        print("Predicted negative:", int(len(pred) - pred.sum()))

        print(
            "Actual positive rate:",
            f"{true.mean() * 100:.2f}%"
        )

        print(
            "Predicted positive rate:",
            f"{pred.mean() * 100:.2f}%"
        )

        print("\nProbability statistics:")

        print("Minimum:", f"{prob.min():.6f}")
        print("Maximum:", f"{prob.max():.6f}")
        print("Mean:", f"{prob.mean():.6f}")
        print("Median:", f"{np.median(prob):.6f}")

        print(
            "Standard deviation:",
            f"{prob.std():.6f}"
        )

    print("\n" + "=" * 65)
    print("DIAGNOSTICS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":

    diagnose_predictions(
        dataset_name="MIMIC",
        max_batches=20
    )
