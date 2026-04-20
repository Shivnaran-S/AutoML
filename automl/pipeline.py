"""
AutoML Pipeline — Main Orchestrator
Chains all 5 modules into a single end-to-end autonomous workflow.

Usage:
    pipeline = AutoMLPipeline(target="SalePrice", task_type="auto")
    pipeline.fit("train.csv")
    pipeline.generate_report()
    preds = pipeline.predict(X_new)
"""

import numpy as np
import pandas as pd
import logging
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split

from .module1_eda      import AutoEDA
from .module2_cleaning  import AutoCleaner
from .module3_features  import AutoFeatureEngineer
from .module4_hpo       import AutoModelSelector
from .module5_report    import AutoReporter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-22s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("AutoML.Pipeline")

BANNER = r"""
╔══════════════════════════════════════════════════════════════╗
║          ⚡  AutoML  –  End-to-End Framework  ⚡             ║
║   22PD28 S Arun Prakash  |  22PD32 Shivnaran S              ║
╚══════════════════════════════════════════════════════════════╝
"""


class AutoMLPipeline:
    """
    Full autonomous AutoML pipeline.

    Parameters
    ----------
    target : str
        Name of the target column.
    task_type : str
        'auto' (default) | 'binary_classification' | 'multiclass_classification' | 'regression'
    test_size : float
        Fraction of data to hold out for evaluation.
    n_trials : int
        Bayesian optimisation trials per model.
    n_cv : int
        Cross-validation folds.
    ensemble_top_k : int
        Number of top models to include in the ensemble.
    output_dir : str
        Where to save the HTML report and model artefacts.
    verbose : bool
    random_state : int
    """

    def __init__(
        self,
        target: str,
        task_type: str = "auto",
        test_size: float = 0.2,
        n_trials: int = 20,
        n_cv: int = 5,
        ensemble_top_k: int = 3,
        output_dir: str = "outputs",
        verbose: bool = True,
        random_state: int = 42,
    ):
        self.target        = target
        self.task_type     = task_type
        self.test_size     = test_size
        self.n_trials      = n_trials
        self.n_cv          = n_cv
        self.ensemble_top_k= ensemble_top_k
        self.output_dir    = output_dir
        self.verbose       = verbose
        self.random_state  = random_state

        # Module instances
        self.eda      = AutoEDA(verbose=verbose)
        self.cleaner  = AutoCleaner(verbose=verbose)
        self.fe       = None   # initialised after EDA
        self.selector = None   # initialised after EDA
        self.reporter = AutoReporter(output_dir=output_dir, verbose=verbose)

        # Artefacts
        self.X_test_: pd.DataFrame | None = None
        self.y_test_: pd.Series    | None = None
        self._fitted = False

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def fit(self, data, report: bool = True) -> "AutoMLPipeline":
        print(BANNER)

        # ── Module 1: EDA ──────────────────────────────────────────────
        self._step("1 / 5", "AutoEDA — Exploratory Data Analysis")
        self.eda.fit(data, self.target)
        profile = self.eda.get_profile()
        if self.task_type == "auto":
            self.task_type = self.eda.get_task_type()
        print(self.eda.summary())

        # ── Module 2: Cleaning ─────────────────────────────────────────
        self._step("2 / 5", "AutoCleaner — Data Cleaning & Preprocessing")
        df_raw = self.eda.df.copy()

        # Train / test split BEFORE any fitting (no leakage)
        target_series = df_raw[self.target]
        stratify = (target_series
                    if self.task_type in ("binary_classification",
                                          "multiclass_classification")
                    and target_series.nunique() < 50 else None)
        df_train, df_test = train_test_split(
            df_raw, test_size=self.test_size,
            random_state=self.random_state, stratify=stratify)

        df_train_clean = self.cleaner.fit_transform(
            df_train, profile, self.target, self.task_type)
        df_test_clean  = self.cleaner.transform(df_test)

        # ── Module 3: Feature Engineering ─────────────────────────────
        self._step("3 / 5", "AutoFE — Feature Engineering & Selection")
        self.fe = AutoFeatureEngineer(
            task_type=self.task_type,
            verbose=self.verbose,
        )
        df_train_fe = self.fe.fit_transform(df_train_clean, self.target)

        # Align test set
        if self.target in df_test_clean.columns:
            y_test_raw = df_test_clean[self.target]
            X_test_raw = df_test_clean.drop(columns=[self.target])
        else:
            raise ValueError("Target column missing from test set after cleaning.")

        # Apply FE transform
        df_test_fe  = self.fe.transform(df_test_clean)
        selected    = self.fe.get_selected_features()

        X_train = df_train_fe[selected]
        y_train = df_train_fe[self.target]
        X_test  = df_test_fe[selected] if self.target not in df_test_fe.columns \
                  else df_test_fe.drop(columns=[self.target])[selected]
        y_test  = (df_test_fe[self.target]
                   if self.target in df_test_fe.columns else y_test_raw)

        self.X_test_ = X_test
        self.y_test_ = y_test

        # ── Module 4: HPO & Model Selection ───────────────────────────
        self._step("4 / 5", "AutoHPO — Bayesian Optimisation + Ensemble")
        self.selector = AutoModelSelector(
            task_type=self.task_type,
            n_trials_per_model=self.n_trials,
            n_cv_folds=self.n_cv,
            ensemble_top_k=self.ensemble_top_k,
            verbose=self.verbose,
            random_state=self.random_state,
        )
        self.selector.fit(X_train, y_train)

        # ── Module 5: Report ───────────────────────────────────────────
        if report:
            self._step("5 / 5", "AutoReporter — HTML Report Generation")
            self.generate_report(df_train_clean)

        self._fitted = True
        print("\n✅  AutoML pipeline complete!\n")
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, X) -> np.ndarray:
        self._check_fitted()
        if isinstance(X, pd.DataFrame):
            X = self.fe.transform(X)
            selected = self.fe.get_selected_features()
            X = X[[c for c in selected if c in X.columns]]
        return self.selector.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        self._check_fitted()
        if isinstance(X, pd.DataFrame):
            X = self.fe.transform(X)
            selected = self.fe.get_selected_features()
            X = X[[c for c in selected if c in X.columns]]
        return self.selector.predict_proba(X)

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    def generate_report(self, df_cleaned: pd.DataFrame | None = None,
                         filename: str = "automl_report.html") -> Path:
        self._check_fitted(require_test=True)
        if df_cleaned is None:
            df_cleaned = pd.DataFrame()
        return self.reporter.generate(
            eda_profile   = self.eda.get_profile(),
            df_cleaned    = df_cleaned,
            feature_engineer = self.fe,
            model_selector   = self.selector,
            X_test        = self.X_test_,
            y_test        = self.y_test_,
            target        = self.target,
            task_type     = self.task_type,
            filename      = filename,
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str = "automl_pipeline.pkl"):
        joblib.dump(self, path)
        print(f"Pipeline saved to: {path}")

    @staticmethod
    def load(path: str) -> "AutoMLPipeline":
        return joblib.load(path)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _step(self, step: str, title: str):
        print(f"\n{'─'*62}")
        print(f"  [{step}]  {title}")
        print(f"{'─'*62}")

    def _check_fitted(self, require_test: bool = False):
        if self.selector is None:
            raise RuntimeError("Pipeline not fitted yet. Call .fit() first.")
        if require_test and (self.X_test_ is None or self.y_test_ is None):
            raise RuntimeError("No test set available.")
