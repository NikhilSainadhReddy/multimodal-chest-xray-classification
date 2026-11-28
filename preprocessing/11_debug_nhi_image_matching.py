
import pandas as pd
from pathlib import Path

EXCEL_PATH = Path(
    r"D:\output\nhi\nhi_top3_plus_no_finding_available.xlsx"
)

IMAGE_DIR = Path(
    r"D:\output\nhi\top3_plus_no_finding_images"
)

df = pd.read_excel(EXCEL_PATH)

print("=" * 65)
print("NHI IMAGE MATCHING DIAGNOSTICS")
print("=" * 65)

# 1. Inspect Excel identifiers
print("\nFIRST 10 EXCEL IMAGE IDENTIFIERS")

for value in df["Image Index"].head(10):
    print(repr(value))

# 2. Inspect actual image filenames
print("\nFIRST 10 FILES IN IMAGE FOLDER")

image_files = [
    p for p in IMAGE_DIR.iterdir()
    if p.is_file()
]

for path in image_files[:10]:
    print(repr(path.name))

print("\nTotal files in image folder:", len(image_files))

# 3. Inspect identifier types
print("\nEXCEL COLUMN INFORMATION")
print("Column dtype:", df["Image Index"].dtype)

# 4. Test different filename constructions
print("\nMATCHING TEST")

for value in df["Image Index"].head(10):

    identifier = str(value).strip()

    candidate_1 = IMAGE_DIR / identifier
    candidate_2 = IMAGE_DIR / f"{identifier}.png"

    print("\nIdentifier:", repr(identifier))
    print("Direct match:", candidate_1.is_file())
    print("With .png:", candidate_2.is_file())

# 5. Check actual file extensions
print("\nIMAGE EXTENSIONS")

from collections import Counter

extensions = Counter(
    path.suffix.lower() for path in image_files
)

for extension, count in extensions.items():
    print(extension, ":", count)

print("\nDiagnostics completed.")
