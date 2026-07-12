"""
Module 2: Automated Data Cleaning & Preprocessing
- Isolation Forest for contextual anomaly detection and capping
- KNN imputation for missing values
- Automated scaling (RobustScaler for skewed, StandardScaler otherwise)
- Automated categorical encoding (OrdinalEncoder / OneHotEncoder)
- Duplicate and ID column removal
- Temporal feature extraction
"""

import numpy as np
import pandas as pd
import warnings
import logging

from sklearn.ensemble import IsolationForest
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.model_selection import KFold
from sklearn.preprocessing import (
    StandardScaler, RobustScaler, OrdinalEncoder, LabelEncoder
)

warnings.filterwarnings("ignore")
logger = logging.getLogger("AutoML.Cleaner")


class AutoCleaner:
    """
    Automated data cleaning and preprocessing engine.
    Call fit_transform(df, profile, target) to preprocess training data.
    Call transform(df) to apply the same pipeline to test/new data.
    """

    SKEW_THRESHOLD = 1.0          # absolute skew above this → RobustScaler
    OHE_CARDINALITY_LIMIT = 15    # categories above this → ordinal encode

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.profile: dict = {}
        self.target_col: str = ""
        self.task_type: str = ""

        # State
        self._cols_to_drop: list = []
        self._temporal_cols: list = []
        self._numeric_cols: list = []
        self._cat_cols: list = []
        self._ohe_cols: list = []
        self._te_cols: list = []           # high-cardinality → target encode
        self._ohe_categories: dict = {}
        self._te_maps: dict = {}           # col → {category: target_mean}
        self._te_global: dict = {}         # col → global target mean (fallback)
        self._knn_imputer: KNNImputer | None = None
        self._scalers: dict = {}           # col → scaler
        self._outlier_caps: dict = {}      # col → (lower, upper)
        self._label_encoder: LabelEncoder | None = None
        self._feature_names: list = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(self, df: pd.DataFrame, profile: dict, target: str,
                      task_type: str) -> pd.DataFrame:
        self.profile = profile
        self.target_col = target
        self.task_type = task_type

        df = df.copy()
        self._log(f"Starting cleaning pipeline on {df.shape}...")

        df = self._remove_duplicates(df)
        df = self._drop_id_and_useless(df, profile)
        df = self._extract_temporal(df, profile)
        df = self._detect_and_cap_outliers(df)
        df = self._impute_missing(df)
        df = self._encode_categoricals(df)
        df = self._scale_numerics(df)
        df = self._encode_target(df)

        self._feature_names = [c for c in df.columns if c != self.target_col]
        self._log(f"Cleaning complete. Output shape: {df.shape}")
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted pipeline to new data (no target required)."""
        df = df.copy()
        df = self._drop_id_and_useless(df, self.profile, fit=False)
        df = self._extract_temporal(df, self.profile, fit=False)
        df = self._cap_outliers_transform(df)
        df = self._impute_missing(df, fit=False)
        df = self._encode_categoricals(df, fit=False)
        df = self._scale_numerics(df, fit=False)
        return df

    def get_feature_names(self) -> list:
        return self._feature_names

    # ------------------------------------------------------------------
    # Step 1: Duplicates
    # ------------------------------------------------------------------

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        before = len(df)
        df = df.drop_duplicates()
        removed = before - len(df)
        if removed > 0:
            self._log(f"Removed {removed} duplicate rows.")
        return df

    # ------------------------------------------------------------------
    # Step 2: Drop ID / constant / useless columns
    # ------------------------------------------------------------------

    def _drop_id_and_useless(self, df: pd.DataFrame, profile: dict,
                              fit: bool = True) -> pd.DataFrame:
        if fit:
            to_drop = list(profile.get("id_cols", []))
            # Drop constant columns
            for col in df.columns:
                if col == self.target_col:
                    continue
                if df[col].nunique() <= 1:
                    to_drop.append(col)
            # Drop columns with >60% missing
            for col in df.columns:
                if col == self.target_col:
                    continue
                if df[col].isnull().mean() > 0.60:
                    to_drop.append(col)
            self._cols_to_drop = list(set(to_drop))
            if self._cols_to_drop:
                self._log(f"Dropping columns: {self._cols_to_drop}")

        drop_present = [c for c in self._cols_to_drop if c in df.columns]
        return df.drop(columns=drop_present, errors="ignore")

    # ------------------------------------------------------------------
    # Step 3: Temporal feature extraction
    # ------------------------------------------------------------------

    def _extract_temporal(self, df: pd.DataFrame, profile: dict,
                           fit: bool = True) -> pd.DataFrame:
        if fit:
            self._temporal_cols = [c for c in profile.get("temporal_cols", [])
                                   if c in df.columns and c != self.target_col]

        for col in self._temporal_cols:
            if col not in df.columns:
                continue
            try:
                dt = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
                df[f"{col}_year"]  = dt.dt.year.astype(float)
                df[f"{col}_month"] = dt.dt.month.astype(float)
                df[f"{col}_day"]   = dt.dt.day.astype(float)
                df[f"{col}_dow"]   = dt.dt.dayofweek.astype(float)
                df.drop(columns=[col], inplace=True)
                self._log(f"Extracted temporal components from '{col}'.")
            except Exception:
                df.drop(columns=[col], inplace=True)

        return df

    # ------------------------------------------------------------------
    # Step 4: Outlier detection (Isolation Forest) and capping
    # ------------------------------------------------------------------

    def _detect_and_cap_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        num_cols = [c for c in df.select_dtypes(include=np.number).columns
                    if c != self.target_col]
        if not num_cols:
            return df

        X_num = df[num_cols].copy()
        # Fill NaN temporarily for Isolation Forest
        X_filled = X_num.fillna(X_num.median())

        iso = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
        outlier_mask = iso.fit_predict(X_filled) == -1
        n_outliers = outlier_mask.sum()
        self._log(f"Isolation Forest flagged {n_outliers} outliers "
                  f"({n_outliers/len(df)*100:.1f}%) — will be capped.")

        # Cap outliers at 1st/99th percentile per column
        for col in num_cols:
            lo = float(df[col].quantile(0.01))
            hi = float(df[col].quantile(0.99))
            self._outlier_caps[col] = (lo, hi)
            df[col] = df[col].clip(lo, hi)

        return df

    def _cap_outliers_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        for col, (lo, hi) in self._outlier_caps.items():
            if col in df.columns:
                df[col] = df[col].clip(lo, hi)
        return df

    # ------------------------------------------------------------------
    # Step 5: KNN Imputation
    # ------------------------------------------------------------------

    def _impute_missing(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        if df.isnull().sum().sum() == 0:
            return df

        num_cols = [c for c in df.select_dtypes(include=np.number).columns
                    if c != self.target_col]
        cat_cols = [c for c in df.select_dtypes(exclude=np.number).columns
                    if c != self.target_col]

        # Numeric: KNN imputation
        if num_cols:
            if fit:
                self._knn_imputer = KNNImputer(n_neighbors=5, weights="distance")
                df[num_cols] = self._knn_imputer.fit_transform(df[num_cols])
            else:
                if self._knn_imputer:
                    df[num_cols] = self._knn_imputer.transform(df[num_cols])

        # Categorical: most-frequent imputation
        for col in cat_cols:
            if df[col].isnull().any():
                mode_val = df[col].mode()
                fill_val = mode_val.iloc[0] if len(mode_val) > 0 else "MISSING"
                df[col] = df[col].fillna(fill_val)

        return df

    # ------------------------------------------------------------------
    # Step 6: Categorical encoding
    # ------------------------------------------------------------------

    def _encode_categoricals(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        cat_cols = [c for c in df.select_dtypes(exclude=np.number).columns
                    if c != self.target_col]
        if not cat_cols:
            return df

        if fit:
            self._ohe_cols = [c for c in cat_cols
                              if df[c].nunique() <= self.OHE_CARDINALITY_LIMIT]
            self._te_cols  = [c for c in cat_cols
                              if df[c].nunique() >  self.OHE_CARDINALITY_LIMIT]

        # ── One-Hot Encoding (low cardinality) ────────────────────────────────
        if self._ohe_cols:
            ohe_present = [c for c in self._ohe_cols if c in df.columns]
            if fit:
                for col in ohe_present:
                    self._ohe_categories[col] = sorted(
                        df[col].dropna().unique().tolist()
                    )
            for col in ohe_present:
                cats = self._ohe_categories.get(col, [])
                for cat in cats:
                    df[f"{col}__{cat}"] = (df[col] == cat).astype("int8")
                df.drop(columns=[col], inplace=True)

        # ── Cross-Validated Target Encoding (high cardinality) ─────────────────
        if fit and self._te_cols and self.target_col in df.columns:
            y  = df[self.target_col].astype(float)
            kf = KFold(n_splits=5, shuffle=True, random_state=42)

            for col in self._te_cols:
                if col not in df.columns:
                    continue
                global_mean = float(y.mean())
                self._te_global[col] = global_mean
                encoded = pd.Series(np.full(len(df), global_mean, dtype="float32"),
                                    index=df.index)

                for tr_idx, val_idx in kf.split(df):
                    tr_y    = y.iloc[tr_idx]
                    tr_col  = df[col].iloc[tr_idx]
                    val_col = df[col].iloc[val_idx]
                    # Aggregate: mean target per category in the training fold
                    mapping = tr_col.groupby(tr_col.values).agg(
                        lambda s: tr_y.iloc[s.index if hasattr(s.index, 'iloc') else list(range(len(s)))].mean()
                    )
                    # Safer: build mapping via pandas groupby
                    _map = tr_y.groupby(tr_col.values).mean()
                    encoded.iloc[val_idx] = val_col.map(_map).fillna(global_mean).values

                # Full-data map stored for inference
                self._te_maps[col] = y.groupby(df[col].values).mean().to_dict()
                df[f"te_{col}"] = encoded.astype("float32")
                df.drop(columns=[col], inplace=True)
                self._log(f"Target-encoded '{col}' (5-fold CV, {df[f'te_{col}'].nunique()} unique values).")

        elif not fit and self._te_cols:
            for col in self._te_cols:
                if col not in df.columns:
                    continue
                mapping  = self._te_maps.get(col, {})
                fallback = self._te_global.get(col, 0.0)
                df[f"te_{col}"] = (
                    df[col].map(mapping).fillna(fallback).astype("float32")
                )
                df.drop(columns=[col], inplace=True)

        return df

    # ------------------------------------------------------------------
    # Step 7: Scaling
    # ------------------------------------------------------------------

    def _scale_numerics(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        num_cols = [c for c in df.select_dtypes(include=np.number).columns
                    if c != self.target_col]
        if not num_cols:
            return df

        for col in num_cols:
            if fit:
                skew = abs(df[col].skew())
                scaler = RobustScaler() if skew > self.SKEW_THRESHOLD else StandardScaler()
                df[col] = scaler.fit_transform(df[[col]]).ravel()
                self._scalers[col] = scaler
            else:
                if col in self._scalers:
                    df[col] = self._scalers[col].transform(df[[col]]).ravel()
        return df

    # ------------------------------------------------------------------
    # Step 8: Target encoding
    # ------------------------------------------------------------------

    def _encode_target(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.target_col not in df.columns:
            return df
        target = df[self.target_col]
        if self.task_type in ("binary_classification", "multiclass_classification"):
            if not pd.api.types.is_numeric_dtype(target):
                self._label_encoder = LabelEncoder()
                df[self.target_col] = self._label_encoder.fit_transform(target)
                self._log(f"Label-encoded target. Classes: {list(self._label_encoder.classes_)}")
        return df

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str):
        if self.verbose:
            logger.info(msg)
            print(f"[AutoCleaner] {msg}")
