import json

def code_cell(source):
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":source}
def md_cell(source):
    return {"cell_type":"markdown","metadata":{},"source":source}

cells = [
md_cell("# ⚡ AutoML Framework — Demo Notebook\n**End-to-End Automated Machine Learning for Tabular Data**  \nAuthors: 22PD28 S Arun Prakash | 22PD32 Shivnaran S\n\nThis notebook demonstrates the full AutoML pipeline across three datasets:\n1. **Binary Classification** — Customer Churn prediction  \n2. **Multi-class Classification** — Flower species (Iris)  \n3. **Regression** — House price prediction\n\nEach run executes all 5 modules autonomously:\n> Module 1 (AutoEDA) → Module 2 (AutoCleaner) → Module 3 (AutoFE) → Module 4 (AutoHPO) → Module 5 (Report)"),

code_cell("import warnings, logging\nwarnings.filterwarnings('ignore')\nlogging.getLogger().setLevel(logging.ERROR)\n\nimport pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\n\nfrom automl import AutoMLPipeline\nimport automl\nprint(f'AutoML v{automl.__version__} loaded ✓')"),

md_cell("---\n## 📦 Dataset Exploration"),

code_cell("df_churn = pd.read_csv('demo_data/classification_binary.csv')\nprint(f'Shape: {df_churn.shape}')\nprint(f'Missing values:\\n{df_churn.isnull().sum()[df_churn.isnull().sum()>0]}')\ndf_churn.head()"),

code_cell("ax = df_churn['churn'].value_counts().plot(\n    kind='bar', color=['#4F46E5','#EF4444'], figsize=(5,3), edgecolor='none')\nax.set_title('Churn Distribution'); ax.set_xlabel('')\nax.set_facecolor('#1E293B'); ax.figure.set_facecolor('#0F172A')\nax.tick_params(colors='white'); ax.title.set_color('white')\nplt.tight_layout(); plt.show()"),

md_cell("---\n## 🚀 Demo 1 — Binary Classification: Customer Churn"),

code_cell("pipeline_churn = AutoMLPipeline(\n    target         = 'churn',\n    task_type      = 'auto',\n    test_size      = 0.20,\n    n_trials       = 15,\n    n_cv           = 5,\n    ensemble_top_k = 3,\n    output_dir     = 'outputs',\n    verbose        = True,\n    random_state   = 42,\n)\n\npipeline_churn.fit('demo_data/classification_binary.csv')"),

code_cell("print('\\n Model Leaderboard (CV ROC-AUC)')\nprint(pipeline_churn.selector.score_summary().to_string(index=False))"),

code_cell("from sklearn.metrics import classification_report, roc_auc_score\n\ny_pred  = pipeline_churn.predict(pipeline_churn.X_test_)\ny_proba = pipeline_churn.predict_proba(pipeline_churn.X_test_)[:, 1]\n\nprint(classification_report(pipeline_churn.y_test_, y_pred,\n      target_names=['Stay', 'Churn']))\nprint(f'ROC-AUC: {roc_auc_score(pipeline_churn.y_test_, y_proba):.4f}')"),

code_cell("feats = pipeline_churn.fe.get_selected_features()\nprint(f'Features selected by AutoFE ({len(feats)} total):')\nfor f in feats: print(f'  • {f}')"),

code_cell("import os\nprint(f\"Report saved at: {os.path.abspath('outputs/automl_report.html')}\")\nprint('Open this file in any browser to see the full interactive report.')"),

md_cell("---\n## 🌸 Demo 2 — Multi-class Classification: Iris Species"),

code_cell("df_iris = pd.read_csv('demo_data/classification_multiclass.csv')\nprint(f'Shape: {df_iris.shape}')\nprint(df_iris['target'].value_counts())"),

code_cell("pipeline_iris = AutoMLPipeline(\n    target     = 'target',\n    task_type  = 'auto',\n    n_trials   = 12,\n    n_cv       = 5,\n    output_dir = 'outputs',\n    verbose    = False,\n)\npipeline_iris.fit('demo_data/classification_multiclass.csv', report=True)\n\nfrom sklearn.metrics import accuracy_score, f1_score\ny_pred = pipeline_iris.predict(pipeline_iris.X_test_)\nprint(f'Accuracy      : {accuracy_score(pipeline_iris.y_test_, y_pred):.4f}')\nprint(f'F1 (weighted) : {f1_score(pipeline_iris.y_test_, y_pred, average=\"weighted\"):.4f}')\nprint(pipeline_iris.selector.score_summary().to_string(index=False))"),

md_cell("---\n## 🏠 Demo 3 — Regression: House Price Prediction"),

code_cell("df_house = pd.read_csv('demo_data/regression.csv')\nprint(f'Shape: {df_house.shape}')\ndf_house[['sqft','bedrooms','bathrooms','house_age','sale_price']].describe().round(0)"),

code_cell("fig, ax = plt.subplots(figsize=(8, 3))\nax.hist(df_house['sale_price'], bins=40, color='#4F46E5', edgecolor='none', alpha=.85)\nax.set_xlabel('Sale Price ($)'); ax.set_title('House Price Distribution')\nax.set_facecolor('#1E293B'); fig.set_facecolor('#0F172A')\nax.tick_params(colors='white'); ax.title.set_color('white'); ax.xaxis.label.set_color('white')\nplt.tight_layout(); plt.show()"),

code_cell("pipeline_house = AutoMLPipeline(\n    target     = 'sale_price',\n    task_type  = 'auto',\n    n_trials   = 15,\n    n_cv       = 5,\n    output_dir = 'outputs',\n    verbose    = False,\n)\npipeline_house.fit('demo_data/regression.csv', report=True)\n\nfrom sklearn.metrics import r2_score, mean_absolute_error\nimport numpy as np\n\ny_pred = pipeline_house.predict(pipeline_house.X_test_)\ny_test = pipeline_house.y_test_\nprint(f'R\\u00b2   : {r2_score(y_test, y_pred):.4f}')\nprint(f'MAE  : ${mean_absolute_error(y_test, y_pred):,.0f}')\nprint(f'RMSE : ${np.sqrt(np.mean((y_test.values - y_pred)**2)):,.0f}')\nprint(pipeline_house.selector.score_summary().to_string(index=False))"),

code_cell("fig, ax = plt.subplots(figsize=(6,5))\nax.scatter(y_test, y_pred, alpha=.4, color='#06B6D4', s=15)\nmn, mx = y_test.min(), y_test.max()\nax.plot([mn,mx],[mn,mx], '--', color='#F59E0B', lw=1.5, label='Perfect')\nax.set_xlabel('Actual ($)'); ax.set_ylabel('Predicted ($)')\nax.set_title('House Prices — Actual vs Predicted'); ax.legend()\nax.set_facecolor('#1E293B'); fig.set_facecolor('#0F172A')\nfor item in [ax.title, ax.xaxis.label, ax.yaxis.label]: item.set_color('white')\nax.tick_params(colors='white')\nplt.tight_layout(); plt.show()"),

md_cell("---\n## 💾 Save & Load Pipeline"),

code_cell("pipeline_churn.save('outputs/churn_pipeline.pkl')\n\nfrom automl import AutoMLPipeline\npipeline_loaded = AutoMLPipeline.load('outputs/churn_pipeline.pkl')\n\nsample = pipeline_churn.X_test_.head(5)\npreds  = pipeline_loaded.predict(sample)\nprobas = pipeline_loaded.predict_proba(sample)[:, 1]\n\nprint('Sample predictions (reloaded pipeline):')\nfor i, (p, prob) in enumerate(zip(preds, probas)):\n    label = 'Churn \\u26a0\\ufe0f' if p == 1 else 'Stay  \\u2705'\n    print(f'  Customer {i+1}: {label}  (prob={prob:.3f})')"),

md_cell("---\n## 🔬 Standalone Module Usage"),

code_cell("from automl import AutoEDA\ndf = pd.read_csv('demo_data/classification_binary.csv')\neda = AutoEDA(verbose=False)\neda.fit(df, target='churn')\nprint(eda.summary())"),

md_cell("---\n## ✅ Summary\n\n| Task | Dataset | Key Metric |\n|------|---------|----------|\n| Binary Classification | Customer Churn | ROC-AUC |\n| Multi-class Classification | Iris | F1-weighted |\n| Regression | House Prices | R² / RMSE |\n\n### What the framework automated:\n- **EDA** — semantic type inference, statistical profiling, multicollinearity detection  \n- **Cleaning** — Isolation Forest anomaly capping, KNN imputation, encoding, scaling  \n- **Feature Engineering** — DFS (log, ratios, polynomial interactions) + MI + RF pruning  \n- **HPO** — Bayesian TPE optimisation across GradientBoosting, RandomForest, ExtraTrees, LogReg, SVM  \n- **Ensembling** — Soft-voting ensemble of top-k models  \n- **Reporting** — Full HTML report with embedded charts"),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3","language": "python","name": "python3"},
        "language_info": {"name": "python","version": "3.10.0"}
    },
    "cells": cells
}

with open("AutoML_Demo.ipynb", "w") as f:
    json.dump(notebook, f, indent=1)

print("AutoML_Demo.ipynb created")
