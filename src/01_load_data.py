from pathlib import Path

import pandas as pd
from sklift.datasets import fetch_megafon

# 1. Define project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "megafon"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

# 2. Retrieve dataset
print("Loading MegaFon dataset...")

dataset = fetch_megafon(data_home=str(RAW_DATA_DIR))

X = dataset.data
treatment = dataset.treatment
target = dataset.target

# 3. Combine all components
df = X.copy()

df["treatment"] = pd.Series(treatment).reset_index(drop=True)
df["conversion"] = pd.Series(target).reset_index(drop=True)

# 4. Basic validation
assert len(X) == len(treatment) == len(target), \
    "Dataset components have inconsistent lengths!"

print("\nDataset successfully assembled.")
print(f"Dataset shape: {df.shape}")

# 5. Inspect treatment and conversion values
print("\nTreatment values:")
print(df["treatment"].value_counts(dropna=False))

print("\nConversion values:")
print(df["conversion"].value_counts(dropna=False))

# 6. Calculate conversion rates by treatment group
print("\nConversion rates by treatment group:")

conversion_rates = (
    df.groupby("treatment")["conversion"]
    .agg(["count", "mean", "sum"])
)

conversion_rates["conversion_rate_pct"] = (
    conversion_rates["mean"] * 100
)

print(conversion_rates)

# 7. Save processed dataset
output_path = PROCESSED_DATA_DIR / "megafon.parquet"

df.to_parquet(output_path, index=False)

print(f"\nProcessed dataset saved to: {output_path}")
