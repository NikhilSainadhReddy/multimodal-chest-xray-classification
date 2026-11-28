
import torch
from pathlib import Path

from training.engine import train_one_epoch
from training.evaluate import evaluate_model


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    device,
    epochs=10,
    checkpoint_path="experiments/best_model.pth",
    train_max_batches=None,
    val_max_batches=None
):

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    history = []

    best_val_loss = float("inf")

    for epoch in range(epochs):

        print("\n" + "=" * 60)
        print(f"EPOCH {epoch + 1}/{epochs}")
        print("=" * 60)

        # Training
        train_results = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            max_batches=train_max_batches
        )

        # Validation
        val_results = evaluate_model(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            max_batches=val_max_batches
        )

        train_loss = train_results["loss"]
        val_loss = val_results["loss"]

        print("\nEpoch results:")
        print(f"Training loss:   {train_loss:.6f}")
        print(f"Validation loss: {val_loss:.6f}")

        # Record history
        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss
        }

        history.append(epoch_record)

        # Save best checkpoint
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss
                },
                checkpoint_path
            )

            print("\nBest model checkpoint saved.")

    return {
        "history": history,
        "best_val_loss": best_val_loss,
        "checkpoint_path": str(checkpoint_path)
    }
