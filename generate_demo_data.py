"""
Fetch original, real-world datasets from standard libraries (seaborn, sklearn)
and save them to the demo_data/ directory for use in the AutoML framework demo.
Creates three CSV files:
  - classification_binary.csv (Titanic)
  - classification_multiclass.csv (Iris)
  - regression.csv (California Housing)
"""

import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris, fetch_california_housing
from pathlib import Path

OUT = Path("demo_data")
OUT.mkdir(exist_ok=True)

# ── 1. Binary Classification: Titanic Survival (Seaborn) ───────────────────
print("Fetching Titanic dataset...")
df_titanic = sns.load_dataset('titanic')
# Drop 'alive' as it perfectly correlates with 'survived'
df_titanic.drop(columns=['alive'], inplace=True, errors='ignore')
out_binary = OUT / "classification_binary.csv"
df_titanic.to_csv(out_binary, index=False)
print(f"Saved binary classification (Titanic): {df_titanic.shape} -> {out_binary}")


# ── 2. Multi-class Classification: Iris Species (Sklearn) ─────────────────
print("\nFetching Iris dataset...")
iris = load_iris(as_frame=True)
df_iris = iris.frame.copy()
# Rename target classes for clarity
df_iris["target"] = iris.target_names[iris.target]
out_multi = OUT / "classification_multiclass.csv"
df_iris.to_csv(out_multi, index=False)
print(f"Saved multiclass classification (Iris): {df_iris.shape} -> {out_multi}")


# ── 3. Regression: California Housing (Sklearn) ───────────────────────────
print("\nFetching California Housing dataset...")
california = fetch_california_housing(as_frame=True)
df_cali = california.frame.copy()
out_reg = OUT / "regression.csv"
df_cali.to_csv(out_reg, index=False)
print(f"Saved regression (California Housing): {df_cali.shape} -> {out_reg}")


print("\n✅ All real-world demo datasets downloaded and saved in ./demo_data/")
