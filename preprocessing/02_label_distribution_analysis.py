
import pandas as pd
import numpy as np

# ==========================================
# 1. Load datasets
# ==========================================

MIMIC_PATH = r"D:\output\mimic\mimic_top3_plus_no_finding_available.xlsx"

NHI_PATH = r"D:\output\nhi\nhi_top3_plus_no_finding_available.xlsx"

mimic_df = pd.read_excel(MIMIC_PATH)
nhi_df = pd.read_excel(NHI_PATH)

LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Pneumonia",
    "No Finding"
]


# ==========================================
# 2. Analyze label distributions
# ==========================================

def analyze_labels(df, dataset_name):

    print(f"\n{'='*55}")
    print(f"{dataset_name} LABEL DISTRIBUTION")
    print(f"{'='*55}")

    results = []

    for label in LABELS:

        values = df[label]

        positive = (values == 1).sum()
        negative = (values == 0).sum()
        unknown = values.isna().sum()

        results.append({
            "Label": label,
            "Positive": positive,
            "Negative": negative,
            "Unknown": unknown,
            "Total": len(df),
            "Positive_Percentage": round(
                positive / len(df) * 100, 2
            )
        })

    result_df = pd.DataFrame(results)

    print(result_df.to_string(index=False))

    return result_df


mimic_results = analyze_labels(
    mimic_df, "MIMIC"
)

nhi_results = analyze_labels(
    nhi_df, "NHI"
)


# ==========================================
# 3. Analyze multi-label combinations
# ==========================================

def analyze_combinations(df, dataset_name):

    print(f"\n{'='*55}")
    print(f"{dataset_name} LABEL COMBINATIONS")
    print(f"{'='*55}")

    # Count known positive labels per record
    positive_counts = (
        df[LABELS].eq(1).sum(axis=1)
    )

    print("\nNumber of positive labels per record:")
    print(positive_counts.value_counts().sort_index())

    # Check No Finding and pathology overlap
    pathology_labels = [
        "Atelectasis",
        "Cardiomegaly",
        "Pneumonia"
    ]

    pathology_positive = (
        df[pathology_labels].eq(1).any(axis=1)
    )

    no_finding_positive = df["No Finding"].eq(1)

    print("\nNo Finding and pathology overlap:")
    print(
        "No Finding positive:",
        no_finding_positive.sum()
    )

    print(
        "Pathology positive:",
        pathology_positive.sum()
    )

    print(
        "Both positive:",
        (no_finding_positive & pathology_positive).sum()
    )

    print(
        "Neither positive:",
        (~no_finding_positive & ~pathology_positive).sum()
    )


analyze_combinations(mimic_df, "MIMIC")
analyze_combinations(nhi_df, "NHI")


# ==========================================
# 4. Validate Target Label Count
# ==========================================

print("\n========== TARGET LABEL COUNT VALIDATION ==========")

for name, df in [
    ("MIMIC", mimic_df),
    ("NHI", nhi_df)
]:

    calculated_count = df[LABELS].eq(1).sum(axis=1)

    mismatch = (
        calculated_count != df["Target Label Count"]
    )

    print(f"\n{name}")
    print("Mismatched records:", mismatch.sum())


print("\nLabel analysis completed.")
