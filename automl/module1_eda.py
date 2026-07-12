"""
Module 1: Automated Exploratory Data Analysis (AutoEDA) & Ingestion
- Dynamically ingest data with out-of-core support (Polars / Dask)
- Infer semantic types (continuous, categorical, temporal)
- Generate statistical profiles
- Identify multicollinearity and underlying distributions
- Auto-detect ML task type (binary classification, multiclass, regression)
- Detect class imbalance and recommend a mitigation strategy
"""

import numpy as np
import pandas as pd
import warnings
import logging
from pathlib import Path
from scipy import stats

warnings.filterwarnings("ignore")
logger = logging.getLogger("AutoML.EDA")

# Out-of-core threshold: files larger than this are read lazily
_SIZE_THRESHOLD_BYTES = 500 * 1024 * 1024   # 500 MB


class AutoEDA:
    """
    Automated Exploratory Data Analysis engine.
    Ingests raw tabular data and produces a full statistical profile.
    """

    CATEGORICAL_THRESHOLD = 20      # unique values below this => categorical
    TEMPORAL_KEYWORDS = ["date", "time", "year", "month", "day", "timestamp", "dt"]
    ID_KEYWORDS = ["id", "_id", "index", "uuid", "key", "code"]

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.profile: dict = {}
        self.semantic_types: dict = {}
        self.task_type: str | None = None
        self.target_col: str | None = None
        self.df: pd.DataFrame | None = None
        # Populated by _detect_task_type for classification tasks
        self.imbalance_ratio: float = 1.0
        self.imbalance_strategy: str = "none"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, data, target: str) -> "AutoEDA":
        """Ingest data and run the full EDA pipeline."""
        self.target_col = target
        self.df = self._ingest(data)
        self._log(f"Ingested data: {self.df.shape[0]} rows × {self.df.shape[1]} cols")

        self._infer_semantic_types()
        self._detect_task_type()
        self._build_profile()

        self._log("EDA complete.")
        return self

    def get_profile(self) -> dict:
        return self.profile

    def get_semantic_types(self) -> dict:
        return self.semantic_types

    def get_task_type(self) -> str:
        return self.task_type

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "  AutoEDA Summary",
            "=" * 60,
            f"  Rows              : {self.profile['n_rows']}",
            f"  Columns           : {self.profile['n_cols']}",
            f"  Target            : {self.target_col}",
            f"  Task Type         : {self.task_type}",
            f"  Missing cells     : {self.profile['total_missing']} "
            f"({self.profile['missing_pct']:.1f}%)",
            f"  Duplicate rows    : {self.profile['n_duplicates']}",
            f"  Numeric features  : {len(self.profile['numeric_cols'])}",
            f"  Categorical feats : {len(self.profile['categorical_cols'])}",
            f"  Temporal features : {len(self.profile['temporal_cols'])}",
            f"  ID-like columns   : {self.profile['id_cols']}",
            "=" * 60,
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def _ingest(self, data) -> pd.DataFrame:
        if isinstance(data, pd.DataFrame):
            return data.copy()

        path   = Path(data)
        suffix = path.suffix.lower()
        size   = path.stat().st_size

        _SUPPORTED = {".csv", ".tsv", ".parquet", ".json", ".xlsx", ".xls"}
        if suffix not in _SUPPORTED:
            raise ValueError(f"Unsupported file format: {suffix}")

        # ── Small / binary formats: standard Pandas path ─────────────────────
        if size <= _SIZE_THRESHOLD_BYTES or suffix in (".parquet", ".xlsx", ".xls", ".json"):
            readers = {
                ".csv":     pd.read_csv,
                ".tsv":     lambda p: pd.read_csv(p, sep="\t"),
                ".parquet": pd.read_parquet,
                ".json":    pd.read_json,
                ".xlsx":    pd.read_excel,
                ".xls":     pd.read_excel,
            }
            return readers[suffix](path)

        # ── Large CSV/TSV: out-of-core lazy path ─────────────────────────────
        self._log(
            f"File size {size / 1e6:.0f} MB exceeds {_SIZE_THRESHOLD_BYTES // 1e6:.0f} MB "
            "threshold — using out-of-core ingestion."
        )
        try:
            import polars as pl
            scan_fn = pl.scan_csv if suffix == ".csv" else (
                lambda p: pl.scan_csv(str(p), separator="\t"))
            df_polars = scan_fn(str(path)).collect(streaming=True)
            self._log("Polars streaming ingestion complete.")
            return df_polars.to_pandas()
        except ImportError:
            self._log("Polars not found — falling back to Dask.")
        except Exception as e:
            self._log(f"Polars failed ({e}) — falling back to Dask.")

        try:
            import dask.dataframe as dd
            self._log("Using Dask chunked compute.")
            return dd.read_csv(str(path)).compute()
        except ImportError:
            self._log("Dask not found — falling back to chunked Pandas read.")

        self._log("Using pandas chunked read (100k rows/chunk).")
        return pd.concat(
            pd.read_csv(path, chunksize=100_000), ignore_index=True
        )

    # ------------------------------------------------------------------
    # Semantic type inference
    # ------------------------------------------------------------------

    def _infer_semantic_types(self):
        df = self.df
        types = {}
        for col in df.columns:
            if col == self.target_col:
                types[col] = "target"
                continue
            col_lower = col.lower()
            # ID check
            if any(kw in col_lower for kw in self.ID_KEYWORDS):
                types[col] = "id"
                continue
            # Temporal check
            if any(kw in col_lower for kw in self.TEMPORAL_KEYWORDS):
                types[col] = "temporal"
                continue
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                types[col] = "temporal"
                continue
            # Try parsing as datetime
            if df[col].dtype == object:
                try:
                    pd.to_datetime(df[col].dropna().head(50), infer_datetime_format=True)
                    types[col] = "temporal"
                    continue
                except Exception:
                    pass
            # Numeric vs categorical
            if pd.api.types.is_numeric_dtype(df[col]):
                n_unique = df[col].nunique()
                if n_unique <= self.CATEGORICAL_THRESHOLD and n_unique / len(df) < 0.05:
                    types[col] = "categorical"
                else:
                    types[col] = "continuous"
            else:
                types[col] = "categorical"

        self.semantic_types = types
        self._log(f"Inferred semantic types for {len(types)} columns.")

    # ------------------------------------------------------------------
    # Task type detection
    # ------------------------------------------------------------------

    def _detect_task_type(self):
        target   = self.df[self.target_col]
        n_unique = target.nunique()

        if pd.api.types.is_numeric_dtype(target) and n_unique > 20:
            self.task_type = "regression"
        elif n_unique == 2:
            self.task_type = "binary_classification"
        else:
            self.task_type = "multiclass_classification"

        # ── Class imbalance detection (classification only) ───────────────────
        self.imbalance_ratio    = 1.0
        self.imbalance_strategy = "none"
        if self.task_type != "regression":
            vc = target.value_counts()
            self.imbalance_ratio = float(vc.iloc[0] / max(vc.iloc[-1], 1))
            if self.imbalance_ratio > 20:
                self.imbalance_strategy = "smote+class_weight"
            elif self.imbalance_ratio > 5:
                self.imbalance_strategy = "smote"
            elif self.imbalance_ratio > 2:
                self.imbalance_strategy = "class_weight"
            else:
                self.imbalance_strategy = "none"

        self._log(
            f"Detected task type: {self.task_type} "
            f"(target has {n_unique} unique values, "
            f"imbalance ratio={self.imbalance_ratio:.1f}, "
            f"strategy={self.imbalance_strategy})"
        )

    # ------------------------------------------------------------------
    # Statistical profile
    # ------------------------------------------------------------------

    def _build_profile(self):
        df = self.df
        st = self.semantic_types

        numeric_cols = [c for c, t in st.items() if t == "continuous"]
        cat_cols     = [c for c, t in st.items() if t == "categorical"]
        temporal_cols= [c for c, t in st.items() if t == "temporal"]
        id_cols      = [c for c, t in st.items() if t == "id"]

        total_cells = df.shape[0] * df.shape[1]
        total_missing = int(df.isnull().sum().sum())

        # Per-column stats
        col_stats = {}
        for col in df.columns:
            s = df[col]
            stat = {
                "dtype": str(s.dtype),
                "semantic_type": st.get(col, "unknown"),
                "n_missing": int(s.isnull().sum()),
                "missing_pct": round(s.isnull().mean() * 100, 2),
                "n_unique": int(s.nunique()),
            }
            if st.get(col) == "continuous":
                desc = s.describe()
                stat.update({
                    "mean": round(float(desc["mean"]), 4),
                    "std": round(float(desc["std"]), 4),
                    "min": round(float(desc["min"]), 4),
                    "25%": round(float(desc["25%"]), 4),
                    "median": round(float(desc["50%"]), 4),
                    "75%": round(float(desc["75%"]), 4),
                    "max": round(float(desc["max"]), 4),
                    "skewness": round(float(s.skew()), 4),
                    "kurtosis": round(float(s.kurtosis()), 4),
                })
                # Normality test (Shapiro on sample)
                sample = s.dropna().sample(min(500, len(s.dropna())), random_state=42)
                if len(sample) >= 3:
                    _, p_val = stats.shapiro(sample)
                    stat["is_normal_p05"] = bool(p_val > 0.05)
            elif st.get(col) == "categorical":
                vc = s.value_counts(normalize=True)
                stat["top_categories"] = vc.head(5).to_dict()
                stat["entropy"] = round(float(stats.entropy(s.value_counts())), 4)
            col_stats[col] = stat

        # Multicollinearity — vectorized upper-triangle extraction
        corr_pairs = []
        if len(numeric_cols) >= 2:
            corr_matrix = df[numeric_cols].corr().abs()
            # Mask to strict upper triangle — O(n²) but fully vectorized
            upper_mask = np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
            high_corr  = (
                corr_matrix
                .where(upper_mask)
                .stack()
            )
            high_corr = high_corr[high_corr > 0.85]
            for (col_a, col_b), r in high_corr.items():
                corr_pairs.append({
                    "col_a": col_a,
                    "col_b": col_b,
                    "correlation": round(float(r), 4),
                })

        self.profile = {
            "n_rows": int(df.shape[0]),
            "n_cols": int(df.shape[1]),
            "total_missing": total_missing,
            "missing_pct": round(total_missing / total_cells * 100, 2),
            "n_duplicates": int(df.duplicated().sum()),
            "numeric_cols": numeric_cols,
            "categorical_cols": cat_cols,
            "temporal_cols": temporal_cols,
            "id_cols": id_cols,
            "column_stats": col_stats,
            "high_correlation_pairs": corr_pairs,
            "task_type": self.task_type,
            "target_col": self.target_col,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str):
        if self.verbose:
            logger.info(msg)
            print(f"[AutoEDA] {msg}")
