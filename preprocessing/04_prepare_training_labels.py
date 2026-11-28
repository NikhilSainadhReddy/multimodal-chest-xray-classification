
import pandas as pd
from pathlib import Path

MIMIC_PATH = Path(
    r"D:\output\mimic\mimic_top3_plus_no_finding_available.xlsx"
)
NHI_PATH = Path(
    r"D:\output\nhi\nhi_top3_plus_no_finding_available.xlsx"
)

MIMIC_OUTPUT = Path(
    r"D:\output\mimic\mimic_training_ready.xlsx"
)
NHI_OUTPUT = Path(
    r"D:\output\nhi\nhi_training_ready.xlsx"
)

LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Pneumonia",
    "No Finding"
]

# Load original datasets
mimic = pd.read_excel(MIMIC_PATH)
nhi = pd.read_excel(NHI_PATH)

# Preserve original files; modify only in-memory copies
for label in LABELS:
    mimic[label] = mimic[label].fillna(0).astype(int)
    nhi[label] = nhi[label].fillna(0).astype(int)

# Verify that all labels are binary
for name, df in [("MIMIC", mimic), ("NHI", nhi)]:
    print(f"\n{name} LABEL DISTRIBUTION")
    for label in LABELS:
        print(
            f"{label}: "
            f"Positive={(df[label] == 1).sum()}, "
            f"Negative={(df[label] == 0).sum()}"
        )

    # Check No Finding consistency
    pathology_present = df[
        ["Atelectasis", "Cardiomegaly", "Pneumonia"]
    ].eq(1).any(axis=1)

    no_finding_present = df["No Finding"] == 1

    print(
        "No Finding and pathology both positive:",
        (no_finding_present & pathology_present).sum()
    )

# Save separate training-ready copies
mimic.to_excel(MIMIC_OUTPUT, index=False)
nhi.to_excel(NHI_OUTPUT, index=False)

print("\nTraining-ready datasets saved successfully.")
print(MIMIC_OUTPUT)
print(NHI_OUTPUT)
