
import numpy as np

from models.metrics import (
    calculate_metrics,
    print_metrics
)


# Synthetic example for testing only
# 8 samples, 4 labels

y_true = np.array([
    [1, 0, 0, 1],
    [0, 1, 0, 1],
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [1, 0, 0, 1],
    [0, 0, 1, 0],
    [1, 1, 0, 1],
    [0, 0, 0, 1]
])

y_prob = np.array([
    [0.90, 0.20, 0.10, 0.95],
    [0.15, 0.85, 0.20, 0.80],
    [0.85, 0.30, 0.90, 0.25],
    [0.25, 0.90, 0.15, 0.85],
    [0.80, 0.10, 0.30, 0.90],
    [0.20, 0.25, 0.80, 0.20],
    [0.75, 0.80, 0.15, 0.95],
    [0.10, 0.20, 0.25, 0.75]
])

results = calculate_metrics(
    y_true,
    y_prob,
    threshold=0.5
)

print_metrics(results)

print("\nMETRICS TEST PASSED")
