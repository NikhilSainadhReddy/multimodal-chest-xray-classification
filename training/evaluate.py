
import torch
import numpy as np

from models.metrics import calculate_metrics


def evaluate_model(
    model,
    val_loader,
    criterion,
    device,
    threshold=0.5,
    max_batches=None
):
    """
    Evaluate a model without updating its parameters.

    max_batches:
        Optional limit for pipeline testing.
        None means evaluate the complete validation dataset.
    """

    model.eval()

    total_loss = 0.0
    total_samples = 0
    processed_batches = 0

    all_targets = []
    all_probabilities = []

    with torch.inference_mode():

        for batch_index, batch in enumerate(val_loader):

            if (
                max_batches is not None
                and batch_index >= max_batches
            ):
                break

            images = batch["image"].to(device)
            demographics = batch["demographics"].to(device)
            labels = batch["labels"].to(device)

            # Forward pass only
            logits = model(images, demographics)

            # Calculate validation loss
            loss = criterion(logits, labels)

            # Convert logits into probabilities
            probabilities = torch.sigmoid(logits)

            batch_size = images.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size
            processed_batches += 1

            all_targets.append(labels.cpu().numpy())
            all_probabilities.append(
                probabilities.cpu().numpy()
            )

    if total_samples == 0:
        raise ValueError("No validation batches were processed.")

    average_loss = total_loss / total_samples

    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probabilities, axis=0)

    metrics = calculate_metrics(
        y_true,
        y_prob,
        threshold=threshold
    )

    return {
        "loss": average_loss,
        "samples": total_samples,
        "batches": processed_batches,
        "metrics": metrics,
        "targets": y_true,
        "probabilities": y_prob
    }
