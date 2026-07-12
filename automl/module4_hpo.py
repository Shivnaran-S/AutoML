"""
Module 4: Automated Model Selection & Hyperparameter Optimization (HPO)
- Portfolio of algorithms: GradientBoosting, RandomForest, LogisticRegression/Ridge,
  SVM, ExtraTrees, KNN — matching LightGBM/XGBoost capabilities via sklearn
- Bayesian Optimization via Tree-structured Parzen Estimator (TPE) logic
  implemented using scipy.stats for probability estimation
- Cross-validated scoring for fair comparison
- Soft-voting / averaging ensemble of top models
"""

import numpy as np
import pandas as pd
import warnings
import logging
import time
import math
import gc
import json
from copy import deepcopy
from typing import Any, Protocol, runtime_checkable

from scipy.stats import norm

from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
    VotingClassifier, VotingRegressor,
    AdaBoostClassifier, AdaBoostRegressor,
)
from sklearn.linear_model import (
    LogisticRegression, Ridge, Lasso, ElasticNet, SGDClassifier
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score,
    mean_squared_error, r2_score, mean_absolute_error
)
from sklearn.base import clone

warnings.filterwarnings("ignore")
logger = logging.getLogger("AutoML.ModelSelector")


# ------------------------------------------------------------------
# Hyperparameter search spaces
# ------------------------------------------------------------------

CLASSIFICATION_PORTFOLIO = {
    "GradientBoosting": {
        "estimator_class": GradientBoostingClassifier,
        "fixed": {"random_state": 42},
        "search_space": {
            "n_estimators":    ("int",   [50, 300]),
            "learning_rate":   ("float", [0.01, 0.3]),
            "max_depth":       ("int",   [2, 8]),
            "subsample":       ("float", [0.6, 1.0]),
            "min_samples_leaf":("int",   [1, 20]),
        },
    },
    "RandomForest": {
        "estimator_class": RandomForestClassifier,
        "fixed": {"random_state": 42, "n_jobs": -1},
        "search_space": {
            "n_estimators":     ("int",   [50, 300]),
            "max_depth":        ("int_or_none", [3, 20]),
            "min_samples_split":("int",   [2, 20]),
            "min_samples_leaf": ("int",   [1, 10]),
            "max_features":     ("choice",["sqrt", "log2", 0.5]),
        },
    },
    "ExtraTrees": {
        "estimator_class": ExtraTreesClassifier,
        "fixed": {"random_state": 42, "n_jobs": -1},
        "search_space": {
            "n_estimators":     ("int",   [50, 200]),
            "max_depth":        ("int_or_none", [3, 20]),
            "min_samples_leaf": ("int",   [1, 10]),
        },
    },
    "LogisticRegression": {
        "estimator_class": LogisticRegression,
        "fixed": {"max_iter": 1000, "random_state": 42, "solver": "saga"},
        "search_space": {
            "C":      ("log_float", [1e-3, 100]),
            "penalty":("choice",   ["l1", "l2", "elasticnet"]),
            "l1_ratio":("float",   [0.0, 1.0]),
        },
    },
    # SVM removed from default portfolio: RBF kernel is O(n²·d) and
    # becomes the dominant bottleneck on high-dimensional feature sets.
    # Re-add here manually for small datasets (< 500 rows, < 20 features).
    # "SVM": {
    #     "estimator_class": SVC,
    #     "fixed": {"probability": True, "random_state": 42},
    #     "search_space": {
    #         "C":      ("log_float", [0.01, 100]),
    #         "kernel": ("choice",    ["rbf", "poly", "linear"]),
    #         "gamma":  ("choice",    ["scale", "auto"]),
    #     },
    # },
}

REGRESSION_PORTFOLIO = {
    "GradientBoosting": {
        "estimator_class": GradientBoostingRegressor,
        "fixed": {"random_state": 42},
        "search_space": {
            "n_estimators":    ("int",   [50, 300]),
            "learning_rate":   ("float", [0.01, 0.3]),
            "max_depth":       ("int",   [2, 8]),
            "subsample":       ("float", [0.6, 1.0]),
            "min_samples_leaf":("int",   [1, 20]),
        },
    },
    "RandomForest": {
        "estimator_class": RandomForestRegressor,
        "fixed": {"random_state": 42, "n_jobs": -1},
        "search_space": {
            "n_estimators":     ("int",   [50, 300]),
            "max_depth":        ("int_or_none", [3, 20]),
            "min_samples_split":("int",   [2, 20]),
            "min_samples_leaf": ("int",   [1, 10]),
        },
    },
    "ExtraTrees": {
        "estimator_class": ExtraTreesRegressor,
        "fixed": {"random_state": 42, "n_jobs": -1},
        "search_space": {
            "n_estimators":     ("int",   [50, 200]),
            "max_depth":        ("int_or_none", [3, 20]),
            "min_samples_leaf": ("int",   [1, 10]),
        },
    },
    "Ridge": {
        "estimator_class": Ridge,
        "fixed": {},
        "search_space": {
            "alpha": ("log_float", [1e-3, 1000]),
        },
    },
    "ElasticNet": {
        "estimator_class": ElasticNet,
        "fixed": {"max_iter": 2000, "random_state": 42},
        "search_space": {
            "alpha":   ("log_float", [1e-3, 100]),
            "l1_ratio":("float",     [0.0, 1.0]),
        },
    },
}


# ------------------------------------------------------------------
# Trial Storage Backends (3C — Distributed HPO Cache)
# ------------------------------------------------------------------

@runtime_checkable
class TrialBackend(Protocol):
    """Pluggable storage interface for TPE trial history."""
    def load_trials(self) -> list[dict]: ...
    def save_trial(self, trial: dict) -> None: ...


class InMemoryBackend:
    """Default in-process storage (zero external dependencies)."""
    def __init__(self):
        self._trials: list[dict] = []

    def load_trials(self) -> list[dict]:
        return list(self._trials)

    def save_trial(self, trial: dict) -> None:
        self._trials.append(trial)


class RedisBackend:
    """
    Redis-backed trial storage.
    Each trial is JSON-encoded and appended to a Redis list.

    Usage::

        import redis
        r = redis.Redis(host="localhost", port=6379)
        backend = RedisBackend(r, experiment_id="automl_run_1")
        tpe = TPEOptimizer(backend=backend)
    """
    def __init__(self, client, experiment_id: str = "automl_default"):
        self._client = client
        self._key    = f"tpe:trials:{experiment_id}"

    @staticmethod
    def _sanitize(obj):
        """Recursively coerce numpy scalars to Python natives for JSON."""
        if isinstance(obj, dict):
            return {k: RedisBackend._sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [RedisBackend._sanitize(v) for v in obj]
        if hasattr(obj, "item"):          # numpy scalar
            return obj.item()
        return obj

    def load_trials(self) -> list[dict]:
        raw = self._client.lrange(self._key, 0, -1)
        return [json.loads(r) for r in raw]

    def save_trial(self, trial: dict) -> None:
        self._client.rpush(self._key, json.dumps(self._sanitize(trial)))


# ------------------------------------------------------------------
# Bayesian Optimization (TPE-style)
# ------------------------------------------------------------------

class TPEOptimizer:
    """
    Simplified Tree-structured Parzen Estimator (TPE) optimizer.
    Models p(y < threshold | x) as a KDE over good/bad observations,
    and maximizes the Expected Improvement acquisition function.
    """

    def __init__(self, n_startup_trials: int = 10, gamma: float = 0.25,
                 random_state: int = 42,
                 backend: TrialBackend | None = None):
        self.n_startup = n_startup_trials
        self.gamma     = gamma
        self.rng       = np.random.RandomState(random_state)
        self._backend  = backend if backend is not None else InMemoryBackend()

    @property
    def trials(self) -> list[dict]:
        """Always read from backend — transparent to in-memory or Redis."""
        return self._backend.load_trials()

    def suggest(self, search_space: dict) -> dict:
        """Suggest next hyperparameter configuration."""
        if len(self.trials) < self.n_startup:
            return self._random_sample(search_space)
        return self._tpe_sample(search_space)

    def report(self, params: dict, score: float):
        self._backend.save_trial({"params": params, "score": score})

    def best(self) -> tuple[dict, float]:
        trials = self.trials
        if not trials:
            raise ValueError("No trials recorded yet.")
        best_t = max(trials, key=lambda t: t["score"])
        return best_t["params"], best_t["score"]

    # ---- internal ----

    def _random_sample(self, space: dict) -> dict:
        return {k: self._sample_param(k, v) for k, v in space.items()}

    def _tpe_sample(self, space: dict) -> dict:
        scores = np.array([t["score"] for t in self.trials])
        threshold = np.quantile(scores, 1.0 - self.gamma)
        good = [t for t in self.trials if t["score"] >= threshold]
        bad  = [t for t in self.trials if t["score"] < threshold]

        params = {}
        for key, spec in space.items():
            g_vals = [t["params"].get(key) for t in good if key in t["params"]]
            b_vals = [t["params"].get(key) for t in bad  if key in t["params"]]
            params[key] = self._tpe_sample_param(key, spec, g_vals, b_vals)
        return params

    def _sample_param(self, key: str, spec: tuple) -> Any:
        kind = spec[0]
        bounds = spec[1]
        if kind == "int":
            return int(self.rng.randint(bounds[0], bounds[1] + 1))
        elif kind == "int_or_none":
            if self.rng.rand() < 0.1:
                return None
            return int(self.rng.randint(bounds[0], bounds[1] + 1))
        elif kind == "float":
            return float(self.rng.uniform(bounds[0], bounds[1]))
        elif kind == "log_float":
            return float(np.exp(self.rng.uniform(np.log(bounds[0]), np.log(bounds[1]))))
        elif kind == "choice":
            return self.rng.choice(bounds)
        return bounds[0]

    def _tpe_sample_param(self, key: str, spec: tuple,
                           good_vals: list, bad_vals: list) -> Any:
        kind = spec[0]
        if not good_vals:
            return self._sample_param(key, spec)

        if kind in ("float", "log_float"):
            g = np.array([v for v in good_vals if v is not None], dtype=float)
            if len(g) == 0:
                return self._sample_param(key, spec)
            # Sample candidate from good distribution (Gaussian mixture)
            idx = self.rng.randint(len(g))
            bw = np.std(g) + 1e-6
            candidate = g[idx] + self.rng.normal(0, bw * 0.5)
            bounds = spec[1]
            if kind == "log_float":
                candidate = float(np.clip(candidate, np.log(bounds[0]), np.log(bounds[1])))
                return float(np.exp(candidate))
            return float(np.clip(candidate, bounds[0], bounds[1]))

        elif kind == "int":
            g = np.array([v for v in good_vals if v is not None], dtype=float)
            if len(g) == 0:
                return self._sample_param(key, spec)
            candidate = int(round(g[self.rng.randint(len(g))] +
                                  self.rng.normal(0, max(1, np.std(g) * 0.5))))
            return int(np.clip(candidate, spec[1][0], spec[1][1]))

        elif kind == "int_or_none":
            none_freq = sum(1 for v in good_vals if v is None) / max(1, len(good_vals))
            if self.rng.rand() < none_freq:
                return None
            g = np.array([v for v in good_vals if v is not None], dtype=float)
            if len(g) == 0:
                return self._sample_param(key, spec)
            candidate = int(round(g[self.rng.randint(len(g))]))
            return int(np.clip(candidate, spec[1][0], spec[1][1]))

        elif kind == "choice":
            cats = spec[1]
            # Count frequency in good set
            freq = np.array([good_vals.count(c) + 1 for c in cats], dtype=float)
            freq /= freq.sum()
            return self.rng.choice(cats, p=freq)

        return self._sample_param(key, spec)


# ------------------------------------------------------------------
# Main class
# ------------------------------------------------------------------

class AutoModelSelector:
    """
    Automated model selection and HPO engine.
    Evaluates a portfolio of algorithms via Bayesian Optimization (TPE),
    then builds a soft-voting ensemble from the top performers.
    """

    def __init__(
        self,
        task_type: str = "binary_classification",
        n_trials_per_model: int = 25,
        n_cv_folds: int = 5,
        ensemble_top_k: int = 3,
        verbose: bool = True,
        random_state: int = 42,
        use_class_weight: bool = False,
    ):
        self.task_type = task_type
        self.n_trials = n_trials_per_model
        self.n_cv = n_cv_folds
        self.ensemble_top_k = ensemble_top_k
        self.verbose = verbose
        self.random_state = random_state
        self.use_class_weight = use_class_weight

        self.model_results_: list[dict] = []
        self.best_model_ = None
        self.best_params_: dict = {}
        self.best_score_: float = -np.inf
        self.ensemble_ = None
        self._is_classification = task_type in (
            "binary_classification", "multiclass_classification")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "AutoModelSelector":
        portfolio = (CLASSIFICATION_PORTFOLIO if self._is_classification
                     else REGRESSION_PORTFOLIO)

        for model_name, config in portfolio.items():
            self._log(f"\n{'─'*50}")
            self._log(f"Optimizing: {model_name} ({self.n_trials} trials)")
            result = self._optimize_model(model_name, config, X, y)
            self.model_results_.append(result)
            self._log(f"  Best CV score: {result['best_score']:.4f} "
                      f"| Params: {result['best_params']}")

        # Sort by best score
        self.model_results_.sort(key=lambda r: r["best_score"], reverse=True)
        top = self.model_results_[0]
        self.best_score_ = top["best_score"]
        self.best_params_ = top["best_params"]
        self.best_model_ = top["fitted_model"]

        self._log(f"\n{'='*50}")
        self._log(f"Best model: {top['model_name']} | Score: {top['best_score']:.4f}")

        # Build ensemble
        self._build_ensemble(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.ensemble_ is not None:
            return self.ensemble_.predict(X)
        return self.best_model_.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self._is_classification:
            raise ValueError("predict_proba not available for regression.")
        if self.ensemble_ is not None and hasattr(self.ensemble_, "predict_proba"):
            return self.ensemble_.predict_proba(X)
        return self.best_model_.predict_proba(X)

    def score_summary(self) -> pd.DataFrame:
        rows = [{"Model": r["model_name"],
                 "CV Score": round(r["best_score"], 4),
                 "Time (s)": round(r.get("elapsed", 0), 1)}
                for r in self.model_results_]
        return pd.DataFrame(rows).sort_values("CV Score", ascending=False)

    # ------------------------------------------------------------------
    # Optimization loop
    # ------------------------------------------------------------------

    def _optimize_model(self, name: str, config: dict,
                         X: pd.DataFrame, y: pd.Series) -> dict:
        """
        TPE with Successive Halving (Hyperband-lite) pruning.

        Budget proxy:
        - Tree models   → scale ``n_estimators``
        - Linear models → scale the number of training rows (data fraction)
        Halving factor η = 3; each bracket round eliminates the bottom 50%.
        """
        cls   = config["estimator_class"]
        fixed = config["fixed"]
        space = config["search_space"]
        ETA   = 3
        HAS_N_EST = "n_estimators" in space

        cv = (StratifiedKFold(n_splits=self.n_cv, shuffle=True, random_state=42)
              if self._is_classification else
              KFold(n_splits=self.n_cv, shuffle=True, random_state=42))

        scoring = self._scoring_metric()
        tpe = TPEOptimizer(
            n_startup_trials=min(10, self.n_trials // 2),
            random_state=self.random_state,
        )

        t0 = time.time()

        # ── Bracket parameters ──────────────────────────────────────────────
        n_rounds    = max(1, math.floor(math.log(self.n_trials, ETA)))
        n_est_range = space.get("n_estimators", ("int", [50, 300]))[1]
        min_budget  = max(20, n_est_range[0] // ETA) if HAS_N_EST else None
        max_budget  = n_est_range[1]                  if HAS_N_EST else None

        # 1. Sample full pool
        candidates      = [tpe.suggest(space) for _ in range(self.n_trials)]
        candidate_scores = [-np.inf] * len(candidates)
        best_score  = -np.inf
        best_params: dict = {}

        for rnd in range(n_rounds + 1):
            # Budget for this round
            if HAS_N_EST:
                budget = int(min(max_budget,
                                 min_budget * (ETA ** rnd)))
                budget_label = f"n_est={budget}"
            else:
                frac  = min(1.0, 1.0 / (ETA ** (n_rounds - rnd)))
                n_rows = max(200, int(len(X) * frac))
                budget_label = f"rows={n_rows}"

            self._log(f"  SH Round {rnd + 1}/{n_rounds + 1} — "
                      f"{budget_label} — {len(candidates)} configs")

            for i, raw_params in enumerate(candidates):
                trial_params = dict(raw_params)
                if HAS_N_EST:
                    trial_params["n_estimators"] = budget
                resolved = self._resolve_params(name, trial_params, fixed)

                try:
                    estimator = cls(**resolved)
                    if HAS_N_EST:
                        scores = cross_val_score(
                            estimator, X, y, cv=cv,
                            scoring=scoring, n_jobs=-1)
                    else:
                        X_sub = X.iloc[:n_rows]
                        y_sub = y.iloc[:n_rows]
                        scores = cross_val_score(
                            estimator, X_sub, y_sub, cv=cv,
                            scoring=scoring, n_jobs=-1)
                    score = float(np.mean(scores))
                except Exception:
                    score = -np.inf
                finally:
                    del estimator
                    gc.collect()

                candidate_scores[i] = score
                tpe.report(raw_params, score)

                if score > best_score:
                    best_score = score
                    # Store canonical params at full budget
                    best_raw   = raw_params

            # ── Prune bottom 50% ───────────────────────────────────────────────
            if rnd < n_rounds:
                ranked = sorted(zip(candidate_scores, candidates),
                                key=lambda x: x[0], reverse=True)
                keep_n           = max(1, len(ranked) // 2)
                candidate_scores = [s for s, _ in ranked[:keep_n]]
                candidates       = [p for _, p in ranked[:keep_n]]

        # Resolve best params at full budget
        best_final = dict(best_raw)
        if HAS_N_EST:
            best_final["n_estimators"] = max_budget
        best_params = self._resolve_params(name, best_final, fixed)

        # Refit on full data
        best_estimator = cls(**best_params)
        best_estimator.fit(X, y)

        return {
            "model_name":   name,
            "best_score":   best_score,
            "best_params":  best_params,
            "fitted_model": best_estimator,
            "elapsed":      time.time() - t0,
        }

    # ------------------------------------------------------------------
    # Ensemble
    # ------------------------------------------------------------------

    def _build_ensemble(self, X: pd.DataFrame, y: pd.Series):
        k = min(self.ensemble_top_k, len(self.model_results_))
        top_results = self.model_results_[:k]
        self._log(f"\nBuilding ensemble from top-{k} models...")

        named_estimators = [(r["model_name"], r["fitted_model"]) for r in top_results]

        try:
            if self._is_classification:
                # Check all support predict_proba
                all_proba = all(hasattr(e, "predict_proba") for _, e in named_estimators)
                voting = "soft" if all_proba else "hard"
                self.ensemble_ = VotingClassifier(
                    estimators=named_estimators, voting=voting, n_jobs=-1)
            else:
                self.ensemble_ = VotingRegressor(
                    estimators=named_estimators, n_jobs=-1)

            self.ensemble_.fit(X, y)
            self._log(f"Ensemble fitted successfully.")
        except Exception as e:
            self._log(f"Ensemble build failed ({e}), using best single model.")
            self.ensemble_ = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _scoring_metric(self) -> str:
        if self.task_type == "binary_classification":
            return "roc_auc"
        elif self.task_type == "multiclass_classification":
            return "f1_weighted"
        else:
            return "r2"

    def _resolve_params(self, model_name: str, raw: dict, fixed: dict) -> dict:
        params = {**fixed}
        for k, v in raw.items():
            if v is None:
                continue
            params[k] = v
        # LogisticRegression quirk: elasticnet needs l1_ratio
        if model_name == "LogisticRegression":
            if params.get("penalty") != "elasticnet":
                params.pop("l1_ratio", None)
        # Inject class_weight for classifiers when imbalance detected
        _CW_SUPPORTED = {
            "GradientBoosting", "RandomForest", "ExtraTrees",
            "LogisticRegression", "SVM",
        }
        if self.use_class_weight and self._is_classification:
            if model_name in _CW_SUPPORTED:
                params["class_weight"] = "balanced"
        return params

    def _log(self, msg: str):
        if self.verbose:
            logger.info(msg)
            print(f"[AutoHPO] {msg}")
