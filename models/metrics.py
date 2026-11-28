
import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix
)


LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Pneumonia",
    "No Finding"
]


def calculate_metrics(y_true, y_prob, threshold=0.5):

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)

    if y_true.shape != y_prob.shape:
        raise ValueError("Target and prediction shapes differ.")

    if y_true.ndim != 2 or y_true.shape[1] != len(LABELS):
        raise ValueError("Expected arrays with four label columns.")

    if not np.isfinite(y_prob).all():
        raise ValueError("Predictions contain non-finite values.")

    y_pred = (y_prob >= threshold).astype(int)

    results = {}

    for index, label in enumerate(LABELS):

        true = y_true[:, index]
        prob = y_prob[:, index]
        pred = y_pred[:, index]

        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(
            true,
            pred,
            labels=[0, 1]
        ).ravel()

        precision = precision_score(
            true, pred, zero_division=0
        )

        sensitivity = recall_score(
            true, pred, zero_division=0
        )

        specificity = (
            tn / (tn + fp)
            if (tn + fp) > 0 else np.nan
        )

        f1 = f1_score(
            true, pred, zero_division=0
        )

        balanced_acc = (
            (sensitivity + specificity) / 2
            if np.isfinite(specificity) else np.nan
        )

        # AUROC requires both classes to be present
        if len(np.unique(true)) == 2:
            auroc = roc_auc_score(true, prob)
        else:
            auroc = np.nan

        # Average precision
        if true.sum() > 0:
            auprc = average_precision_score(true, prob)
        else:
            auprc = np.nan

        results[label] = {
            "AUROC": auroc,
            "AUPRC": auprc,
            "Precision": precision,
            "Sensitivity": sensitivity,
            "Specificity": specificity,
            "F1": f1,
            "Balanced Accuracy": balanced_acc
        }

    # Macro averages
    metric_names = [
        "AUROC",
        "AUPRC",
        "Precision",
        "Sensitivity",
        "Specificity",
        "F1",
        "Balanced Accuracy"
    ]

    results["Macro Average"] = {}

    for metric in metric_names:

        values = [
            results[label][metric]
            for label in LABELS
        ]

        results["Macro Average"][metric] = (
            float(np.nanmean(values))
            if np.isfinite(values).any()
            else np.nan
        )

    # Micro F1
    results["Micro Average"] = {
        "F1": f1_score(
            y_true.flatten(),
            y_pred.flatten(),
            zero_division=0
        )
    }

    return results


def print_metrics(results):

    for label, metrics in results.items():

        print("\n" + label)
        print("-" * 50)

        for metric, value in metrics.items():

            if np.isfinite(value):
                print(f"{metric}: {value:.4f}")
            else:
                print(f"{metric}: Undefined")
