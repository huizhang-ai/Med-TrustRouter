from __future__ import annotations

import os
import random
import sys
import warnings
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from typing import Dict, List, Sequence

import numpy as np

_LIGHTGBM_IMPORT_ERROR = None
try:  # pragma: no cover - exercised when the optional dependency is installed.
    import lightgbm as lgb
    # LightGBM heads are fitted on a bare numpy matrix, so single-row numpy predicts
    # trip sklearn's "X does not have valid feature names" check on every call. The
    # mismatch is benign here (we never rely on column names); silence just this
    # message so the threshold-calibration sweep is not drowned in I/O.
    warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
except Exception as exc:  # pragma: no cover - exercised only in incomplete envs.
    lgb = None
    _LIGHTGBM_IMPORT_ERROR = exc

_SKLEARN_IMPORT_ERROR = None
try:  # pragma: no cover - exercised when the dependency is installed.
    import sklearn
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except Exception as exc:  # pragma: no cover - exercised only in incomplete envs.
    sklearn = None
    ConvergenceWarning = None
    LogisticRegression = None
    MLPClassifier = None
    make_pipeline = None
    StandardScaler = None
    _SKLEARN_IMPORT_ERROR = exc


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def allow_centroid_fallback() -> bool:
    """Return whether the legacy nearest-centroid backend is explicitly allowed."""
    return _env_flag("MED_HL_ALLOW_CENTROID_FALLBACK")


def requested_cate_backend() -> str:
    raw = os.environ.get("MED_HL_CATE_BACKEND", "").strip().lower() or "lightgbm"
    aliases = {
        "lgbm": "lightgbm",
        "centroid": "nearest_centroid_legacy",
        "nearest_centroid": "nearest_centroid_legacy",
    }
    backend = aliases.get(raw, raw)
    allowed = {"lightgbm", "logistic", "mlp", "nearest_centroid_legacy"}
    if backend not in allowed:
        raise ValueError(
            f"Unsupported MED_HL_CATE_BACKEND={raw!r}; expected one of "
            f"{', '.join(sorted(allowed))}."
        )
    return backend


def _package_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def lightgbm_available() -> bool:
    return lgb is not None


def sklearn_available() -> bool:
    return sklearn is not None


def _head_type_name(head: object) -> str:
    steps = getattr(head, "steps", None)
    if steps:
        return type(steps[-1][1]).__name__
    return type(head).__name__


def _head_type_counts(heads_by_action: Dict[str, List[object]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for heads in heads_by_action.values():
        for head in heads:
            name = _head_type_name(head)
            counts[name] = counts.get(name, 0) + 1
    return counts


def cate_backend_metadata(model: "MultiTreatmentCATE | None" = None) -> Dict[str, object]:
    requested_backend = requested_cate_backend()
    backend = requested_backend
    if requested_backend == "lightgbm" and not lightgbm_available():
        backend = "unavailable"
    elif requested_backend in {"logistic", "mlp"} and not sklearn_available():
        backend = "unavailable"
    elif requested_backend == "nearest_centroid_legacy" and not allow_centroid_fallback():
        backend = "unavailable"
    metadata: Dict[str, object] = {
        "requested_cate_backend": requested_backend,
        "cate_backend": backend,
        "python_executable": sys.executable,
        "lightgbm_version": _package_version("lightgbm"),
        "sklearn_version": _package_version("scikit-learn"),
        "numpy_version": np.__version__,
        "allow_centroid_fallback": allow_centroid_fallback(),
        "prediction_cache_enabled": True,
    }
    if _LIGHTGBM_IMPORT_ERROR is not None:
        metadata["lightgbm_import_error"] = repr(_LIGHTGBM_IMPORT_ERROR)
    if _SKLEARN_IMPORT_ERROR is not None:
        metadata["sklearn_import_error"] = repr(_SKLEARN_IMPORT_ERROR)
    if model is not None:
        metadata["n_bootstrap"] = model.n_bootstrap
        metadata["random_state"] = model.random_state
        metadata["feature_count"] = len(model.feature_keys)
        metadata["head_type_counts"] = _head_type_counts(model.bootstrap_heads)
    return metadata


class _ConstantHead:
    def __init__(self, probability: float):
        self.probability = float(min(1.0, max(0.0, probability)))

    def predict_proba(self, X):
        return np.array([[1.0 - self.probability, self.probability] for _ in range(len(X))])


class _NearestCentroidLegacyHead:
    def __init__(self):
        self.pos = None
        self.neg = None
        self.base = 0.5

    def fit(self, X, y):
        y = np.asarray(y, dtype=int)
        self.base = float(np.mean(y)) if len(y) else 0.5
        if len(set(y.tolist())) < 2:
            return _ConstantHead(self.base)
        self.pos = np.mean(X[y == 1], axis=0)
        self.neg = np.mean(X[y == 0], axis=0)
        return self

    def predict_proba(self, X):
        rows = []
        for row in np.asarray(X, dtype=float):
            d_pos = float(np.linalg.norm(row - self.pos))
            d_neg = float(np.linalg.norm(row - self.neg))
            prob = 1.0 / (1.0 + np.exp(d_pos - d_neg))
            rows.append([1.0 - prob, prob])
        return np.array(rows)


def _extract_feature_importance(head: object):
    importance = getattr(head, "feature_importances_", None)
    if importance is not None:
        return importance
    coef = getattr(head, "coef_", None)
    if coef is not None:
        arr = np.asarray(coef, dtype=float)
        return np.mean(np.abs(arr), axis=0) if arr.ndim > 1 else np.abs(arr)
    steps = getattr(head, "steps", None)
    if steps:
        return _extract_feature_importance(steps[-1][1])
    return None


def _fit_one(X, y, seed):
    if len(set(np.asarray(y, dtype=int).tolist())) < 2:
        return _ConstantHead(float(np.mean(y)) if len(y) else 0.5)
    backend = requested_cate_backend()
    if backend == "lightgbm":
        if not lightgbm_available():
            raise ImportError(
                "lightgbm is required for MED_HL_CATE_BACKEND=lightgbm. "
                "Install requirements or explicitly choose another backend."
            )
        model = lgb.LGBMClassifier(
            n_estimators=120,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=5,
            random_state=seed,
            verbose=-1,
        )
        model.fit(X, y)
        return model
    if backend == "logistic":
        if not sklearn_available():
            raise ImportError("scikit-learn is required for MED_HL_CATE_BACKEND=logistic.")
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, solver="lbfgs", random_state=seed),
        )
        model.fit(X, y)
        return model
    if backend == "mlp":
        if not sklearn_available():
            raise ImportError("scikit-learn is required for MED_HL_CATE_BACKEND=mlp.")
        model = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(32,),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                learning_rate_init=1e-3,
                max_iter=200,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=seed,
            ),
        )
        model.fit(X, y)
        return model
    if backend == "nearest_centroid_legacy" and allow_centroid_fallback():
        return _NearestCentroidLegacyHead().fit(X, y)
    raise RuntimeError(
        "MED_HL_CATE_BACKEND=nearest_centroid_legacy also requires "
        "MED_HL_ALLOW_CENTROID_FALLBACK=1; this backend is only for legacy "
        "nearest-centroid sensitivity checks."
    )


@dataclass
class MultiTreatmentCATE:
    actions: Sequence[str]
    n_bootstrap: int = 30
    random_state: int = 0
    feature_keys: List[str] = field(default_factory=list)
    bootstrap_heads: Dict[str, List[object]] = field(default_factory=dict)
    # Per-(action, feature-vector) prediction cache. Predictions are deterministic
    # given the fitted heads, so memoizing lets the threshold-calibration grid reuse
    # the same per-group predictions across all candidate thresholds instead of
    # recomputing them (critical for LightGBM heads, where single-row predicts dominate).
    _pred_cache: Dict[str, Dict[tuple, List[float]]] = field(default_factory=dict, repr=False)

    def fit(self, rows: Sequence[Dict[str, object]], feature_keys: Sequence[str]) -> "MultiTreatmentCATE":
        self.feature_keys = list(feature_keys)
        self._pred_cache = {}
        rng = random.Random(self.random_state)
        for action in self.actions:
            subset = [row for row in rows if row.get("action") == action]
            if not subset:
                self.bootstrap_heads[action] = []
                continue
            X = np.array([[float(row.get(key, 0.0)) for key in self.feature_keys] for row in subset], dtype=float)
            y = np.array([int(row.get("correct", 0)) for row in subset], dtype=int)
            n = len(subset)
            heads = []
            for boot in range(max(1, self.n_bootstrap)):
                idx = [rng.randrange(n) for _ in range(n)]
                heads.append(_fit_one(X[idx], y[idx], seed=self.random_state * 1000 + boot))
            self.bootstrap_heads[action] = heads
        return self

    def _predict_proba_bootstrap(self, action: str, features: Dict[str, float]) -> List[float]:
        heads = self.bootstrap_heads.get(action) or []
        if not heads:
            return [0.5]
        vec = tuple(float(features.get(key, 0.0)) for key in self.feature_keys)
        cache = self._pred_cache.setdefault(action, {})
        cached = cache.get(vec)
        if cached is not None:
            return cached
        x = np.array([vec], dtype=float)
        preds = [float(head.predict_proba(x)[0, 1]) for head in heads]
        cache[vec] = preds
        return preds

    def predict_kte(self, features: Dict[str, float]) -> Dict[str, float]:
        baseline_action = self.actions[0]
        baseline = float(np.mean(self._predict_proba_bootstrap(baseline_action, features)))
        return {
            action: float(np.mean(self._predict_proba_bootstrap(action, features)) - baseline)
            for action in self.actions
        }

    def predict_uncertainty(self, features: Dict[str, float]) -> Dict[str, float]:
        return {
            action: float(np.std(self._predict_proba_bootstrap(action, features)))
            for action in self.actions
        }

    def backend_metadata(self) -> Dict[str, object]:
        return cate_backend_metadata(self)

    def feature_importance(self) -> Dict[str, List[Dict[str, float]]]:
        """Return mean normalized feature importance per action when supported."""
        out: Dict[str, List[Dict[str, float]]] = {}
        for action, heads in self.bootstrap_heads.items():
            values = np.zeros(len(self.feature_keys), dtype=float)
            used = 0
            for head in heads:
                importance = _extract_feature_importance(head)
                if importance is None:
                    continue
                arr = np.asarray(importance, dtype=float)
                if len(arr) != len(self.feature_keys):
                    continue
                values += arr
                used += 1
            if used:
                values /= used
            else:
                out[action] = []
                continue
            total = float(np.sum(values))
            rows = [
                {
                    "feature": feature,
                    "importance": float(value),
                    "share": float(value / total) if total else 0.0,
                }
                for feature, value in zip(self.feature_keys, values)
            ]
            out[action] = sorted(rows, key=lambda row: row["importance"], reverse=True)
        return out
