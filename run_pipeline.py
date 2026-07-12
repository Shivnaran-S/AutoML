"""
End-to-End AutoML Run Script
Exercises all upgraded features:
  - Out-of-core routing (small file → standard Pandas path)
  - Imbalance detection + class_weight / SMOTE
  - Cross-validated target encoding
  - Tabular NLP (TF-IDF) on text columns
  - Cyclical/rolling time-series features
  - Successive Halving TPE
  - Strict sklearn pipeline serialization
"""

import sys
from pathlib import Path

# ── Ensure package resolves from project root ──────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from automl import AutoMLPipeline

if __name__ == "__main__":
    DATA   = "demo_data/classification_binary.csv"
    TARGET = "survived"

    pipeline = AutoMLPipeline(
        target          = TARGET,
        task_type       = "auto",       # let EDA auto-detect
        test_size       = 0.20,
        n_trials        = 20,           # 20 TPE trials per model (SH prunes internally)
        n_cv            = 5,
        ensemble_top_k  = 3,
        output_dir      = "outputs",
        verbose         = True,
        random_state    = 42,
    )

    pipeline.fit(DATA, report=True)

    # ── Evaluation ─────────────────────────────────────────────────────────
    print("\n" + "═" * 62)
    print("  Model Leaderboard")
    print("═" * 62)
    print(pipeline.selector.score_summary().to_string(index=False))

    # ── Test-set predictions ────────────────────────────────────────────────
    import numpy as np
    from sklearn.metrics import classification_report, roc_auc_score

    X_test = pipeline.X_test_
    y_test = pipeline.y_test_

    preds = pipeline.predict(X_test)
    try:
        probas = pipeline.predict_proba(X_test)[:, 1]
        auc    = roc_auc_score(y_test, probas)
        print(f"\n  Hold-out ROC-AUC : {auc:.4f}")
    except Exception:
        pass

    print("\n  Classification Report (Hold-out):")
    print(classification_report(y_test, preds, digits=4))

    # ── Save the strict sklearn pipeline ───────────────────────────────────
    pipeline.save("outputs/automl_pipeline.pkl")
    print("\n  Verify: sklearn_pipeline_ keys →",
          [name for name, _ in pipeline.sklearn_pipeline_.steps])

    print("\n✅  Run complete. Report → outputs/automl_report.html")
