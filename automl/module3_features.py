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

from sklearn.feature_extraction.text import TfidfVectorizer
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
        # NLP
        self._tfidf_cols: list = []
        self._tfidf_vectorizers: dict = {}
        # Time-series
        self._cyclical_cols: dict = {}    # col → period
        self._rolling_sort_col: str | None = None
        self._rolling_num_cols: list = []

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
        # ── Stage 0: NLP on text columns ─────────────────────────────────────
        X = self._apply_tfidf(X, fit=fit)

        # ── Stage 1 (fit): Log transforms + ratio pairs + cyclical + rolling ──
        num_cols = X.select_dtypes(include=np.number).columns.tolist()

        # Cyclical & rolling features from temporal components
        X = self._synthesize_cyclical_features(X, fit=fit)
        X = self._synthesize_rolling_features(X, fit=fit)

        # Refresh num_cols after cyclical drops
        num_cols = X.select_dtypes(include=np.number).columns.tolist()

        if fit:
            # Log transforms for positive skewed cols
            self._log_cols = [
                col for col in num_cols
                if X[col].min() > 0 and abs(X[col].skew()) > 1.0
            ]

            # Ratio features (top pairs by variance)
            self._ratio_pairs = []
            if len(num_cols) >= 2:
                variances = X[num_cols].var().sort_values(ascending=False)
                top_cols  = variances.head(min(10, len(num_cols))).index.tolist()
                for a, b in combinations(top_cols, 2):
                    self._ratio_pairs.append((a, b))
                    if len(self._ratio_pairs) >= 30:
                        break

            # Polynomial interactions (degree 2, no bias) on top-N cols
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
                X[f"log1p_{col}"] = np.log1p(X[col].clip(lower=0)).astype("float32")

        # Apply ratio features
        for a, b in self._ratio_pairs:
            if a in X.columns and b in X.columns:
                denom = X[b].replace(0, np.nan)
                X[f"ratio_{a}_over_{b}"] = (X[a] / denom).fillna(0).astype("float32")

        # Apply polynomial interactions
        if self._poly is not None and self._poly_source_cols:
            src_present = [c for c in self._poly_source_cols if c in X.columns]
            if src_present:
                poly_arr  = self._poly.transform(X[src_present].fillna(0))
                poly_names = self._poly.get_feature_names_out(src_present)
                for i, name in enumerate(poly_names):
                    if " " in name:   # interaction term only
                        clean = f"poly_{name.replace(' ', '_x_')}"
                        X[clean] = poly_arr[:, i].astype("float32")

        # Cap total features
        if fit:
            non_target = list(X.columns)
            if len(non_target) > self.max_generated_features:
                orig_cols = set(num_cols)
                gen_cols  = [c for c in non_target if c not in orig_cols]
                gen_var   = X[gen_cols].var().sort_values(ascending=False)
                keep_gen  = gen_var.head(
                    self.max_generated_features - len(orig_cols)).index.tolist()
                X = X[list(orig_cols) + keep_gen]
            self._generated_feature_names = X.columns.tolist()

        # Memory optimisation: downcast all floats to float32
        X = self._downcast_dtypes(X)
        return X

    # ------------------------------------------------------------------
    # Tabular NLP
    # ------------------------------------------------------------------

    def _detect_text_cols(self, X: pd.DataFrame) -> list:
        """Flag object columns with avg token count ≥ 3 as free-text."""
        text_cols = []
        for col in X.select_dtypes(include="object").columns:
            mean_tokens = X[col].dropna().str.split().str.len().mean()
            if mean_tokens is not None and mean_tokens >= 3:
                text_cols.append(col)
        return text_cols

    def _apply_tfidf(self, X: pd.DataFrame, fit: bool = True,
                     max_features: int = 30) -> pd.DataFrame:
        """
        Fit/transform TF-IDF vectorizers on detected text columns.
        Produces at most `max_features` dense columns per text column.
        The source text column is dropped after transformation.
        """
        if fit:
            self._tfidf_cols = self._detect_text_cols(X)
            self._tfidf_vectorizers = {}
            for col in self._tfidf_cols:
                vec = TfidfVectorizer(
                    max_features=max_features,
                    sublinear_tf=True,        # log(1+tf)
                    strip_accents="unicode",
                    ngram_range=(1, 2),        # unigrams + bigrams
                    min_df=2,
                )
                vec.fit(X[col].fillna("").astype(str))
                self._tfidf_vectorizers[col] = vec
                self._log(f"TF-IDF fitted on '{col}' "
                          f"({len(vec.get_feature_names_out())} terms).")

        for col in self._tfidf_cols:
            if col not in X.columns:
                continue
            vec = self._tfidf_vectorizers.get(col)
            if vec is None:
                continue
            tfidf_arr = vec.transform(
                X[col].fillna("").astype(str)
            ).toarray().astype("float32")
            feat_names = [f"tfidf_{col}_{t}" for t in vec.get_feature_names_out()]
            tfidf_df   = pd.DataFrame(tfidf_arr, columns=feat_names, index=X.index)
            X = pd.concat([X.drop(columns=[col]), tfidf_df], axis=1)

        return X

    # ------------------------------------------------------------------
    # Time-Series: Cyclical & Rolling Features
    # ------------------------------------------------------------------

    _CYCLE_MAP = {   # column suffix → period
        "_month": 12,
        "_dow":    7,
        "_day":   31,
        "_hour":  24,
    }

    def _synthesize_cyclical_features(self, X: pd.DataFrame,
                                       fit: bool = True) -> pd.DataFrame:
        """
        Detect raw temporal component columns and emit sine/cosine encodings.
        Eliminates ordinal discontinuity (e.g. month 12 → month 1).
        """
        if fit:
            self._cyclical_cols = {}
            for col in X.columns:
                for suffix, period in self._CYCLE_MAP.items():
                    if col.endswith(suffix) and pd.api.types.is_numeric_dtype(X[col]):
                        self._cyclical_cols[col] = period
                        break

        for col, period in self._cyclical_cols.items():
            if col not in X.columns:
                continue
            radians = 2 * np.pi * X[col] / period
            X[f"{col}_sin"] = np.sin(radians).astype("float32")
            X[f"{col}_cos"] = np.cos(radians).astype("float32")
            X.drop(columns=[col], inplace=True)

        return X

    def _synthesize_rolling_features(self, X: pd.DataFrame,
                                      fit: bool = True,
                                      windows: list | None = None) -> pd.DataFrame:
        """
        Compute rolling mean/std over numeric cols sorted by a detected *_year col.
        Windows default to [3, 7] rows.
        """
        windows = windows or [3, 7]
        if fit:
            year_cols = [c for c in X.columns if c.endswith("_year")]
            self._rolling_sort_col = year_cols[0] if year_cols else None
            self._rolling_num_cols = (
                X.select_dtypes(include=np.number)
                 .columns.difference(year_cols)
                 .tolist()[:6]          # cap at 6 source cols
            )

        if not self._rolling_sort_col or self._rolling_sort_col not in X.columns:
            return X

        df_sorted = X.sort_values(self._rolling_sort_col)
        for col in self._rolling_num_cols:
            if col not in df_sorted.columns:
                continue
            for w in windows:
                X[f"{col}_roll{w}_mean"] = (
                    df_sorted[col].rolling(w, min_periods=1).mean()
                    .reindex(X.index).astype("float32")
                )
                X[f"{col}_roll{w}_std"] = (
                    df_sorted[col].rolling(w, min_periods=1).std()
                    .fillna(0).reindex(X.index).astype("float32")
                )
        return X

    # ------------------------------------------------------------------
    # Memory utility
    # ------------------------------------------------------------------

    def _downcast_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Downcast float64 → float32 and int64 → smallest int type."""
        for col in df.columns:
            if pd.api.types.is_float_dtype(df[col]):
                df[col] = pd.to_numeric(df[col], downcast="float")
            elif pd.api.types.is_integer_dtype(df[col]):
                df[col] = pd.to_numeric(df[col], downcast="integer")
        return df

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
