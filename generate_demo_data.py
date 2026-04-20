"""
Generate synthetic demo datasets to showcase the AutoML framework.
Creates three CSV files:
  - classification_binary.csv
  - classification_multiclass.csv
  - regression.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.RandomState(42)
OUT = Path("demo_data")
OUT.mkdir(exist_ok=True)

# ── 1. Binary Classification: Customer Churn ──────────────────────────
n = 1500
age           = rng.randint(18, 75, n)
tenure_months = rng.randint(1, 120, n)
monthly_charge= rng.uniform(20, 120, n)
total_charges = tenure_months * monthly_charge + rng.normal(0, 50, n)
num_products  = rng.randint(1, 6, n)
support_calls = rng.randint(0, 15, n)
contract      = rng.choice(["Month-to-month", "One year", "Two year"], n,
                            p=[0.50, 0.30, 0.20])
internet      = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.20])
gender        = rng.choice(["Male", "Female"], n)
signup_date   = pd.to_datetime("2018-01-01") + pd.to_timedelta(
                    rng.randint(0, 365*5, n), unit="D")

# Introduce missing values
mask = rng.rand(n) < 0.06
total_charges[mask] = np.nan
mask2 = rng.rand(n) < 0.04
monthly_charge[np.where(mask2)[0]] = np.nan

# Churn probability
logit = (-3
         + 0.02 * (monthly_charge - 60)
         + 0.8 * (contract == "Month-to-month").astype(float)
         - 0.01 * tenure_months
         + 0.1 * support_calls
         - 0.15 * num_products)
churn_prob = 1 / (1 + np.exp(-logit))
churn = (rng.rand(n) < churn_prob).astype(int)

df_churn = pd.DataFrame({
    "customer_id":    [f"C{i:05d}" for i in range(n)],
    "gender":          gender,
    "age":             age,
    "signup_date":     signup_date,
    "tenure_months":   tenure_months,
    "contract_type":   contract,
    "internet_service":internet,
    "monthly_charges": monthly_charge,
    "total_charges":   total_charges,
    "num_products":    num_products,
    "support_calls":   support_calls,
    "churn":           churn,
})
df_churn.to_csv(OUT / "classification_binary.csv", index=False)
print(f"Saved binary classification: {df_churn.shape}  churn rate={churn.mean():.2f}")


# ── 2. Multi-class Classification: Iris-style Flower Species ──────────
from sklearn.datasets import load_iris
iris = load_iris(as_frame=True)
df_iris = iris.frame.copy()
df_iris["target"] = iris.target_names[iris.target]
# Add noise + missing
df_iris["petal noise"] = rng.normal(0, 0.3, len(df_iris))
mask = rng.rand(len(df_iris)) < 0.05
df_iris.loc[mask, "sepal length (cm)"] = np.nan

df_iris.to_csv(OUT / "classification_multiclass.csv", index=False)
print(f"Saved multiclass classification: {df_iris.shape}")


# ── 3. Regression: House Price Prediction ─────────────────────────────
n = 1200
sqft         = rng.randint(600, 5000, n)
bedrooms     = rng.randint(1, 6, n)
bathrooms    = rng.uniform(1, 4.5, n).round(1)
age_house    = rng.randint(0, 80, n)
lot_size     = rng.randint(2000, 20000, n)
garage       = rng.randint(0, 3, n)
neighborhood = rng.choice(["Downtown", "Suburbs", "Rural"], n, p=[0.3, 0.5, 0.2])
condition    = rng.choice(["Excellent", "Good", "Fair", "Poor"], n, p=[0.2, 0.45, 0.25, 0.1])
pool         = rng.choice([0, 1], n, p=[0.75, 0.25])

# Price formula
base = (sqft * 120
        + bedrooms * 8000
        + bathrooms * 12000
        - age_house * 500
        + lot_size * 3
        + garage * 10000
        + pool * 25000)
neigh_adj = {"Downtown": 30000, "Suburbs": 0, "Rural": -20000}
cond_adj  = {"Excellent": 20000, "Good": 5000, "Fair": -10000, "Poor": -30000}
base += np.array([neigh_adj[n_] for n_ in neighborhood])
base += np.array([cond_adj[c_]  for c_ in condition])
price = base + rng.normal(0, 20000, n)
price = np.clip(price, 50000, 1_500_000)

# Introduce missing
for col_arr in [age_house, lot_size]:
    idx = rng.choice(n, size=int(n*0.05), replace=False)
    col_arr[idx] = 0  # will become NaN after masking

df_house = pd.DataFrame({
    "sqft":         sqft,
    "bedrooms":     bedrooms,
    "bathrooms":    bathrooms,
    "house_age":    age_house,
    "lot_size":     lot_size,
    "garage_spaces":garage,
    "has_pool":     pool,
    "neighborhood": neighborhood,
    "condition":    condition,
    "sale_price":   price.astype(int),
})
mask_h = rng.rand(n) < 0.05
df_house.loc[mask_h, "bathrooms"] = np.nan

df_house.to_csv(OUT / "regression.csv", index=False)
print(f"Saved regression: {df_house.shape}  price range=${price.min():,.0f}–${price.max():,.0f}")

print("\nAll demo datasets generated in ./demo_data/")
