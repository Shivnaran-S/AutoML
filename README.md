# ⚡ AutoML — End-to-End Automated Machine Learning Framework

**Authors:** 22PD28 S Arun Prakash | 22PD32 Shivnaran S  
**Title:** End-to-End Automated Machine Learning (AutoML): An Autonomous Framework for Data Preparation, Feature Engineering, and Predictive Modeling

---

## Overview

A fully autonomous, modular AutoML framework for tabular data. Pass in a raw CSV (or DataFrame) with a target column — get back an optimised, explainable ML model, a strict `scikit-learn` compatible pipeline, and a full HTML report.

**Supported task types (auto-detected):**
- Binary Classification
- Multi-class Classification
- Regression

---

## Architecture

```
Raw Data
   │
   ▼
┌─────────────────────────────────┐
│  Module 1 · AutoEDA             │  Out-of-core Ingestion (Polars/Dask/Chunking)
│  module1_eda.py                 │  Semantic types · Multicollinearity · Task-type
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  Module 2 · AutoCleaner         │  Isolation Forest anomaly capping
│  module2_cleaning.py            │  KNN imputation · Scaling · Encoding
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  Module 3 · AutoFE              │  Deep Feature Synthesis (log · ratios · poly)
│  module3_features.py            │  TF-IDF (text) · Cyclical/Rolling (time-series)
│                                 │  Mutual Information filter · RF pruning
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  Module 4 · AutoHPO             │  Portfolio: GradientBoosting · RandomForest ·
│  module4_hpo.py                 │  ExtraTrees · LogReg/Ridge · SVM · ElasticNet
│                                 │  Successive Halving / Bayesian Optimisation
│                                 │  Soft-voting ensemble of top-k models
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  Module 5 · AutoReporter        │  Self-contained HTML report
│  module5_report.py              │  EDA charts · Feature importance · Leaderboard
│                                 │  Confusion matrix / ROC / Residuals
└──────────────┬──────────────────┘
               │
               ▼
      Optimised sklearn Pipeline + HTML Report
```

---

## Quick Start

```python
from automl import AutoMLPipeline

pipeline = AutoMLPipeline(
    target         = "churn",      # your target column
    task_type      = "auto",       # auto-detect or specify
    n_trials       = 20,           # HPO trials per model
    n_cv           = 5,            # cross-validation folds
    ensemble_top_k = 3,            # models in ensemble
    output_dir     = "outputs",
)

pipeline.fit("data.csv")           # raw CSV or pd.DataFrame

# Predict
predictions = pipeline.predict(X_new)
probabilities = pipeline.predict_proba(X_new)   # classification only

# Save / load (strict sklearn pipeline)
pipeline.save("my_pipeline.pkl")
pipeline = AutoMLPipeline.load("my_pipeline.pkl")
```

After `fit()`, open `outputs/automl_report.html` in any browser.

---

## Individual Modules

Each module can be used independently:

```python
from automl import AutoEDA, AutoCleaner, AutoFeatureEngineer, AutoModelSelector

# Module 1
eda = AutoEDA()
eda.fit(df, target="price")
print(eda.summary())
profile = eda.get_profile()        # full dict with column stats, correlation pairs, etc.

# Module 2
cleaner = AutoCleaner()
df_clean = cleaner.fit_transform(df_train, profile, target="price", task_type="regression")
df_test_clean = cleaner.transform(df_test)

# Module 3
fe = AutoFeatureEngineer(task_type="regression")
df_fe = fe.fit_transform(df_clean, target="price")
print(fe.get_selected_features())

# Module 4
sel = AutoModelSelector(task_type="regression", n_trials_per_model=25, n_cv_folds=5)
sel.fit(X_train, y_train)
print(sel.score_summary())
preds = sel.predict(X_test)
```

---

## Demo Datasets

The demo notebook automatically fetches and evaluates the framework on standard real-world datasets:

| Dataset | Task | Source | Target |
|------|------|------|--------|
| **Titanic** | Binary Classification | Seaborn (`sns.load_dataset`) | `survived` |
| **Iris** | Multi-class Classification | Sklearn (`load_iris`) | `target` |
| **California Housing** | Regression | Sklearn (`fetch_california_housing`) | `MedHouseVal` |

---

## Demo Notebook

Open `AutoML_Demo.ipynb` in Jupyter. It walks through all three real-world datasets end-to-end and saves the output charts to the `outputs` directory.

```bash
jupyter notebook AutoML_Demo.ipynb
```

---

## Key Design Decisions

| Component | Implementation |
|-----------|---------------|
| Ingestion | Out-of-core chunking via **Polars/Dask** for large datasets. |
| Anomaly detection | `IsolationForest` (contamination=5%) |
| Missing value imputation | `KNNImputer` (k=5, distance-weighted) |
| Feature synthesis | Log1p, ratio features, degree-2 poly, TF-IDF (text), Cyclical/Rolling (temporal) |
| Feature selection | Mutual Information (top 60%) → RF importance threshold |
| HPO algorithm | Successive Halving / Bayesian TPE |
| Pipeline output | Strict `sklearn.pipeline.Pipeline` compatible objects for robust serialization |
| CV metric | ROC-AUC (binary) · F1-weighted (multiclass) · R² (regression) |
| Ensemble | Soft-voting (classification) · Averaging (regression) |

---

## File Structure

```
automl/
├── automl/
│   ├── __init__.py
│   ├── module1_eda.py          # AutoEDA (Out-of-core ingestion)
│   ├── module2_cleaning.py     # AutoCleaner
│   ├── module3_features.py     # AutoFeatureEngineer (TF-IDF, Time-Series)
│   ├── module4_hpo.py          # AutoModelSelector (Successive Halving)
│   ├── module5_report.py       # AutoReporter (Dashboard)
│   └── pipeline.py             # AutoMLPipeline (orchestrator)
├── outputs/                    # generated reports and saved models
├── AutoML_Demo.ipynb           # End-to-end evaluation on famous datasets
├── requirements.txt
└── README.md
```

---

## Requirements

```
numpy · pandas · scikit-learn · scipy · matplotlib · seaborn · joblib
```

Install:
```bash
pip install -r requirements.txt
```
