
import pandas as pd

# ==========================================
# 1. Define dataset paths
# ==========================================

MIMIC_PATH = r"D:\output\mimic\mimic_top3_plus_no_finding_available.xlsx"

NHI_PATH = r"D:\output\nhi\nhi_top3_plus_no_finding_available.xlsx"


# ==========================================
# 2. Load both datasets
# ==========================================

print("Loading MIMIC dataset...")
mimic_df = pd.read_excel(MIMIC_PATH)

print("Loading NHI dataset...")
nhi_df = pd.read_excel(NHI_PATH)


# ==========================================
# 3. Basic dataset information
# ==========================================

print("\n========== MIMIC DATASET ==========")

print("Shape:", mimic_df.shape)
print("\nColumns:")
print(mimic_df.columns.tolist())

print("\nData types:")
print(mimic_df.dtypes)

print("\nFirst 5 records:")
print(mimic_df.head())


print("\n========== NHI DATASET ==========")

print("Shape:", nhi_df.shape)
print("\nColumns:")
print(nhi_df.columns.tolist())

print("\nData types:")
print(nhi_df.dtypes)

print("\nFirst 5 records:")
print(nhi_df.head())


# ==========================================
# 4. Check missing values
# ==========================================

print("\n========== MISSING VALUE ANALYSIS ==========")

print("\nMIMIC missing values:")
print(mimic_df.isnull().sum())

print("\nNHI missing values:")
print(nhi_df.isnull().sum())


# ==========================================
# 5. Verify expected dataset sizes
# ==========================================

print("\n========== DATASET SIZE VALIDATION ==========")

print("Expected MIMIC: 27453")
print("Actual MIMIC:", len(mimic_df))

print("Expected NHI: 23728")
print("Actual NHI:", len(nhi_df))

print("\nDataset inspection completed.")
