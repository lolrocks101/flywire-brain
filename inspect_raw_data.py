"""
inspect_raw_data.py
Stage 1 - Inspect whatever's actually in data/raw/ so the loader gets
written against real column names instead of guessed ones.

Run from the project root:
    python inspect_raw_data.py
"""
import glob
import os
import pandas as pd

RAW_DIR = "data/raw"

paths = sorted(set(
    glob.glob(os.path.join(RAW_DIR, "*.csv")) +
    glob.glob(os.path.join(RAW_DIR, "*.csv.gz"))
))

if not paths:
    print(f"No .csv or .csv.gz files found in {RAW_DIR}/")
    print("Make sure the downloaded files were moved there.")
else:
    for path in paths:
        print("=" * 70)
        print(f"{path}  ({os.path.getsize(path)/1e6:.1f} MB on disk)")
        print("=" * 70)
        try:
            df = pd.read_csv(path)
            print("Shape:", df.shape)
            print("Columns:", df.columns.tolist())
            print()
            print("Dtypes:")
            print(df.dtypes)
            print()
            print("First 3 rows:")
            print(df.head(3).to_string())
        except Exception as e:
            print("Could not read as CSV:", e)
        print()