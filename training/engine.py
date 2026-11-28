
import torch


def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    max_batches=None
):
    """
    Train the model for one epoch.

    max_batches:
        Optional limit for testing the training pipeline.
        None means process the complete DataLoader.
    """

    model.train()

    total_loss = 0.0
    total_samples = 0
    processed_batches = 0

    for batch_index, batch in enumerate(train_loader):

        # Optional limit for pipeline testing
        if (
            max_batches is not None
            and batch_index >= max_batches
        ):
            break

        # Move batch to selected device
        images = batch["image"].to(device)
        demographics = batch["demographics"].to(device)
        labels = batch["labels"].to(device)

        # Clear previous gradients
        optimizer.zero_grad(set_to_none=True)

        # Forward propagation
        logits = model(images, demographics)

        # Calculate loss
        loss = criterion(logits, labels)

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        # Accumulate sample-weighted loss
        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        processed_batches += 1

    if total_samples == 0:
        raise ValueError("No training batches were processed.")

    average_loss = total_loss / total_samples

    return {
        "loss": average_loss,
        "samples": total_samples,
        "batches": processed_batches
    }
