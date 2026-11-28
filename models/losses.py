
import torch
import torch.nn as nn
import pandas as pd

from pathlib import Path


LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Pneumonia",
    "No Finding"
]


def calculate_pos_weights(excel_path, max_weight=20.0):

    df = pd.read_excel(excel_path)

    weights = []

    for label in LABELS:

        positive = (df[label] == 1).sum()
        negative = (df[label] == 0).sum()

        if positive == 0:
            raise ValueError(
                f"No positive examples found for {label}"
            )

        weight = negative / positive

        # Cap extreme class weights
        weight = min(weight, max_weight)

        weights.append(weight)

    return torch.tensor(weights, dtype=torch.float32)


def get_loss_function(loss_type, train_excel, device="cpu"):

    if loss_type == "bce":

        return nn.BCEWithLogitsLoss()

    elif loss_type == "weighted_bce":

        pos_weights = calculate_pos_weights(train_excel)

        pos_weights = pos_weights.to(device)

        return nn.BCEWithLogitsLoss(
            pos_weight=pos_weights
        )

    else:

        raise ValueError(
            "loss_type must be 'bce' or 'weighted_bce'"
        )
