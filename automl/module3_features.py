"""
Module 3: Automated Feature Engineering (AutoFE) & Selection
- Deep Feature Synthesis (DFS): generate complex non-linear feature interactions
  (polynomial combinations, ratio features, log transforms, interaction products)
- Statistical filter: Mutual Information for relevance scoring
- Tree-based feature importance for redundancy pruning
- Curse of dimensionality prevention via automated pruning
"""

import numpy as np
import pandas as pd
import warnings
import logging
from itertools import combinations

from sklearn.feature_selection import (
    mutual_info_classif, mutual_info_regression, SelectPercentile
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures

warnings.filterwarnings("ignore")
logger = logging.getLogger("AutoML.FeatureEngineer")


class AutoFeatureEngineer:
    """
    Automated Feature Engineering and Selection engine.

    Deep Feature Synthesis layer generates derived features from raw inputs,
    then statistical and tree-based filters prune to only high-signal variables.
    """

    def __init__(
        self,
        task_type: str = "binary_classification",
        max_generated_features: int = 200,
        mi_percentile: int = 60,        # keep top 60% by Mutual Information
        rf_importance_threshold: float = 0.001,
        verbose: bool = True,
    ):
        self.task_type = task_type
        self.max_generated_features = max_generated_features
        self.mi_percentile = mi_percentile
        self.rf_importance_threshold = rf_importance_threshold
        self.verbose = verbose

        self._selected_features: list = []
        self._generated_feature_names: list = []
        self._poly: PolynomialFeatures | None = None
        self._poly_source_cols: list = []
        self._ratio_pairs: list = []
        self._log_cols: list = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(self, df: pd.DataFrame, target: str) -> pd.DataFrame:
        """Generate features, then select the best subset."""
        self._target = target
        X = df.drop(columns=[target])
        y = df[target]

        self._log(f"Input: {X.shape[1]} features. Running DFS...")
        X = self._deep_feature_synthesis(X, fit=True)
        self._log(f"After DFS: {X.shape[1]} features. Running selection...")
        X = self._select_features(X, y, fit=True)
        self._log(f"After pruning: {X.shape[1]} features selected.")

        result = X.copy()
        result[target] = y.values
        return result

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted transformations to new data."""
        has_target = self._target in df.columns
        if has_target:
            y = df[self._target]
            X = df.drop(columns=[self._target])
        else:
            X = df.copy()

        X = self._deep_feature_synthesis(X, fit=False)
        # Keep only selected features (fill missing with 0)
        for col in self._selected_features:
            if col not in X.columns:
                X[col] = 0.0
        X = X[self._selected_features]

        if has_target:
            X[self._target] = y.values
        return X

    def get_selected_features(self) -> list:
        return self._selected_features

    # ------------------------------------------------------------------
    # Deep Feature Synthesis
    # ------------------------------------------------------------------

    def _deep_feature_synthesis(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        num_cols = X.select_dtypes(include=np.number).columns.tolist()

        if fit:
            # 1. Log transforms for positive skewed cols
            self._log_cols = []
            for col in num_cols:
                if X[col].min() > 0 and abs(X[col].skew()) > 1.0:
                    self._log_cols.append(col)

            # 2. Ratio features (top pairs by variance)
            self._ratio_pairs = []
            if len(num_cols) >= 2:
                variances = X[num_cols].var().sort_values(ascending=False)
                top_cols = variances.head(min(10, len(num_cols))).index.tolist()
                for a, b in combinations(top_cols, 2):
                    self._ratio_pairs.append((a, b))
                    if len(self._ratio_pairs) >= 30:
                        break

            # 3. Polynomial interactions (degree 2, no bias) on top-N cols
            self._poly_source_cols = []
            if len(num_cols) >= 2:
                top_n = min(8, len(num_cols))
                self._poly_source_cols = num_cols[:top_n]
                self._poly = PolynomialFeatures(
                    degree=2, interaction_only=True, include_bias=False)
                self._poly.fit(X[self._poly_source_cols].fillna(0))

        # Apply log transforms
        for col in self._log_cols:
            if col in X.columns:
                X[f"log1p_{col}"] = np.log1p(X[col].clip(lower=0))

        # Apply ratio features
        for a, b in self._ratio_pairs:
            if a in X.columns and b in X.columns:
                denom = X[b].replace(0, np.nan)
                X[f"ratio_{a}_over_{b}"] = X[a] / denom
                X[f"ratio_{a}_over_{b}"] = X[f"ratio_{a}_over_{b}"].fillna(0)

        # Apply polynomial interactions
        if self._poly is not None and self._poly_source_cols:
            src_present = [c for c in self._poly_source_cols if c in X.columns]
            if src_present:
                poly_arr = self._poly.transform(X[src_present].fillna(0))
                poly_names = self._poly.get_feature_names_out(src_present)
                # Only add interaction terms (x0 x1 style), not original cols
                for i, name in enumerate(poly_names):
                    if " " in name:  # interaction term
                        clean_name = f"poly_{name.replace(' ', '_x_')}"
                        X[clean_name] = poly_arr[:, i]

        # Cap total features
        if fit:
            non_target = [c for c in X.columns]
            if len(non_target) > self.max_generated_features:
                # Keep original + highest variance generated
                orig_cols = set(num_cols)
                gen_cols = [c for c in non_target if c not in orig_cols]
                gen_var = X[gen_cols].var().sort_values(ascending=False)
                keep_gen = gen_var.head(
                    self.max_generated_features - len(orig_cols)).index.tolist()
                X = X[list(orig_cols) + keep_gen]
            self._generated_feature_names = X.columns.tolist()

        return X

    # ------------------------------------------------------------------
    # Feature Selection
    # ------------------------------------------------------------------

    def _select_features(self, X: pd.DataFrame, y: pd.Series,
                          fit: bool = True) -> pd.DataFrame:
        X_filled = X.fillna(0)

        # Stage 1: Mutual Information filter
        if self.task_type == "regression":
            mi_scores = mutual_info_regression(X_filled, y, random_state=42)
        else:
            mi_scores = mutual_info_classif(X_filled, y, random_state=42)

        mi_series = pd.Series(mi_scores, index=X.columns)
        mi_threshold = np.percentile(mi_scores, 100 - self.mi_percentile)
        mi_selected = mi_series[mi_series >= mi_threshold].index.tolist()

        self._log(f"MI filter: {len(mi_selected)}/{len(X.columns)} features pass.")
        X_mi = X_filled[mi_selected]

        # Stage 2: Tree-based importance pruning
        if self.task_type == "regression":
            rf = RandomForestRegressor(n_estimators=100, max_depth=6,
                                       n_jobs=-1, random_state=42)
        else:
            rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                        n_jobs=-1, random_state=42)

        rf.fit(X_mi, y)
        importances = pd.Series(rf.feature_importances_, index=X_mi.columns)
        rf_selected = importances[
            importances >= self.rf_importance_threshold].index.tolist()

        # Always keep at least 5 features
        if len(rf_selected) < 5:
            rf_selected = importances.sort_values(ascending=False).head(5).index.tolist()

        self._log(f"RF importance filter: {len(rf_selected)} features retained.")

        self._selected_features = rf_selected
        self._mi_scores = mi_series
        self._rf_importances = importances.sort_values(ascending=False)

        return X[rf_selected]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str):
        if self.verbose:
            logger.info(msg)
            print(f"[AutoFE] {msg}")
