"""Grouped cross-validation, final model, and model files (plan 003, R6, R8; feature-spec §§5, 7).

The classifier and its settings are the paper's (Methods § Classification); nothing is tuned.
Everything here works on the 9-D feature table; no embeddings or video paths are touched.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from . import SPEC_VERSION, features, featurize, grouping, weights

SEED = 42
N_SPLITS = 5
THRESHOLD = 0.5
EARLY_STOPPING_ROUNDS = 10
DEFAULT_MODELS_DIR = Path("models/detector")
MODEL_FILE = f"detector_v{SPEC_VERSION}.json"
META_FILE = f"detector_v{SPEC_VERSION}.meta.json"

PARAMS: dict[str, Any] = {
    "objective": "binary:logistic",
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": 6,
    "min_child_weight": 1,
    "gamma": 0.1,
    "reg_lambda": 1.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "eval_metric": "logloss",
    "random_state": SEED,
    # One thread: the data is tiny (≈ 300 x 9), so threads only add overhead, and a single
    # thread rules out any run-to-run difference from parallel reductions (AC 11).
    "n_jobs": 1,
}
"""Paper settings (plan 003 AC 3). Early stopping is added only inside cross-validation."""

METRICS: tuple[str, ...] = ("accuracy", "precision", "recall", "f1", "roc_auc")
SUBSETS: tuple[str, ...] = ("original", "Deepfakes")


class TableError(ValueError):
    """The feature table cannot be used for training (wrong version, no usable rows, …)."""


class ModelMismatchError(ValueError):
    """A saved model does not match the running code (feature-spec §5)."""


# --------------------------------------------------------------------------------------------
# Table


@dataclass(frozen=True)
class TrainingData:
    """The ``ok`` rows of a feature table as arrays, plus what was left out."""

    video_ids: list[str]
    subsets: list[str]
    identities: list[str]
    labels: NDArray[np.int64]  # 0 original, 1 deepfake
    x: NDArray[np.float64]  # (n, 9), FEATURE_NAMES order
    groups: NDArray[np.int64]  # identity group per row (grouping.identity_groups)
    total_frames: list[int]
    n_valid: list[int]
    excluded: dict[str, int]  # rows per non-ok status
    feature_table_sha256: str
    model_sha256: str  # buffalo_l SHA-256 the embeddings came from

    def __len__(self) -> int:
        return len(self.video_ids)

    def n_per_subset(self) -> dict[str, int]:
        counts = Counter(self.subsets)
        return {s: counts[s] for s in SUBSETS}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_table(path: Path, model_sha256: str = weights.BUFFALO_L_SHA256) -> TrainingData:
    """Read the feature table and keep the ``status = ok`` rows (feature-spec §7).

    Refuses a table written for another SPEC_VERSION or from embeddings of another face model,
    because a model trained on it would be refused by ``load_model`` later anyway.
    """
    if not path.is_file():
        raise TableError(
            f"feature table {path.name} not found; run "
            "`python -m deepfake_detector.featurize --manifest …` first"
        )
    rows = featurize.read_table(path)
    versions = sorted({r.spec_version for r in rows})
    if versions != [SPEC_VERSION]:
        raise TableError(
            f"feature table has spec_version {versions}, this code needs {SPEC_VERSION}; "
            "run featurize again"
        )
    ok = [r for r in rows if r.status == features.STATUS_OK and r.values is not None]
    if not ok:
        raise TableError("feature table has no rows with status ok")
    shas = sorted({r.model_sha256 for r in ok})
    if shas != [model_sha256]:
        raise TableError(
            "feature table rows come from another face model (model_sha256 differs from "
            "feature-spec §6); run extract and featurize again"
        )
    excluded = Counter(r.status for r in rows if r.status != features.STATUS_OK)
    identities = [r.video.identities for r in ok]
    return TrainingData(
        video_ids=[r.video.video_id for r in ok],
        subsets=[r.video.subset for r in ok],
        identities=identities,
        labels=np.array([r.video.label for r in ok], dtype=np.int64),
        x=np.vstack([r.values for r in ok if r.values is not None]).astype(np.float64),
        groups=np.array(grouping.identity_groups(identities), dtype=np.int64),
        total_frames=[r.total_frames or 0 for r in ok],
        n_valid=[r.n_valid or 0 for r in ok],
        excluded={s: excluded[s] for s in features.STATUSES if s != features.STATUS_OK},
        feature_table_sha256=sha256_file(path),
        model_sha256=shas[0],
    )


# --------------------------------------------------------------------------------------------
# Splits


def outer_folds(labels: NDArray[np.int64], groups: NDArray[np.int64]) -> NDArray[np.int64]:
    """Test-fold number (0 … N_SPLITS-1) of every row: each row is tested exactly once, and a
    group never appears in two folds (checked here, not just trusted)."""
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fold = np.full(labels.shape[0], -1, dtype=np.int64)
    for k, (_train, test) in enumerate(splitter.split(np.zeros(labels.shape[0]), labels, groups)):
        if np.any(fold[test] != -1):
            raise AssertionError("a row was assigned to two test folds")
        fold[test] = k
    if np.any(fold == -1):
        raise AssertionError("a row was never tested")
    check_no_group_leakage(fold, groups)
    return fold


def check_no_group_leakage(fold: NDArray[np.int64], groups: NDArray[np.int64]) -> None:
    """Raise if any identity group sits in more than one fold (train and test would share it)."""
    for g in np.unique(groups):
        if np.unique(fold[groups == g]).size != 1:
            raise AssertionError(f"identity group {int(g)} appears in more than one fold")


def inner_split(
    labels: NDArray[np.int64], groups: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """(fit rows, validation rows) inside an outer training fold: the first split of a grouped,
    stratified 5-fold (≈ 20 % validation). Used only to decide when to stop adding trees."""
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fit, val = next(splitter.split(np.zeros(labels.shape[0]), labels, groups))
    return fit.astype(np.int64), val.astype(np.int64)


# --------------------------------------------------------------------------------------------
# Fitting


def new_classifier(**overrides: Any) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(**{**PARAMS, **overrides})


def fit_with_early_stopping(
    x: NDArray[np.float64], labels: NDArray[np.int64], groups: NDArray[np.int64]
) -> tuple[xgb.XGBClassifier, int]:
    """Fit on an outer training fold with early stopping on an inner grouped validation split.

    Returns the model and its best iteration (0-based; the model predicts with trees
    0 … best_iteration). The outer test fold is never seen here.
    """
    fit, val = inner_split(labels, groups)
    model = new_classifier(early_stopping_rounds=EARLY_STOPPING_ROUNDS)
    model.fit(x[fit], labels[fit], eval_set=[(x[val], labels[val])], verbose=False)
    return model, int(model.best_iteration)


def predict_deepfake(model: xgb.XGBClassifier, x: NDArray[np.float64]) -> NDArray[np.float64]:
    """P(deepfake) per row; an early-stopped model uses its best iteration (xgboost default)."""
    return np.asarray(model.predict_proba(x)[:, 1], dtype=np.float64)


def fold_metrics(labels: NDArray[np.int64], p: NDArray[np.float64]) -> dict[str, float]:
    """Accuracy, precision, recall, F1 (deepfake = positive, threshold 0.5) and ROC AUC.

    ROC AUC is NaN when the fold holds only one class (stratification makes that unlikely).
    """
    pred = (p >= THRESHOLD).astype(np.int64)
    auc = float(roc_auc_score(labels, p)) if np.unique(labels).size == 2 else math.nan
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "roc_auc": auc,
    }


@dataclass(frozen=True)
class FoldResult:
    fold: int
    n_train: int
    n_test: int
    test_counts: dict[int, int]  # label → rows in the test fold
    best_iteration: int
    metrics: dict[str, float]


@dataclass(frozen=True)
class CVResult:
    folds: list[FoldResult]
    fold_of_row: NDArray[np.int64]
    p_deepfake: NDArray[np.float64]  # out-of-fold probability per row
    feature_idx: tuple[int, ...]

    def summary(self) -> dict[str, dict[str, float]]:
        """``{metric: {"mean": …, "std": …}}`` over folds; std is the sample std (ddof = 1)."""
        out: dict[str, dict[str, float]] = {}
        for m in METRICS:
            values = np.array([f.metrics[m] for f in self.folds], dtype=np.float64)
            out[m] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
            }
        return out

    def confusion(self, labels: NDArray[np.int64]) -> NDArray[np.int64]:
        """Pooled 2 x 2 confusion matrix over all out-of-fold predictions:
        rows = true (original, deepfake), columns = predicted."""
        pred = (self.p_deepfake >= THRESHOLD).astype(np.int64)
        return np.asarray(confusion_matrix(labels, pred, labels=[0, 1]), dtype=np.int64)


def cross_validate(
    data: TrainingData,
    feature_idx: Sequence[int] | None = None,
    fold_of_row: NDArray[np.int64] | None = None,
) -> CVResult:
    """Grouped, stratified 5-fold CV of the paper's XGBoost (plan 003 AC 2-4).

    ``feature_idx`` picks a subset of the 9 features (default: all, in §3 order).
    ``fold_of_row`` reuses a fold assignment (default: ``outer_folds``); the folds depend only
    on labels and groups, so every feature subset sees the same splits.
    """
    idx = tuple(range(len(features.FEATURE_NAMES))) if feature_idx is None else tuple(feature_idx)
    if not idx:
        raise ValueError("feature_idx must name at least one feature")
    folds = outer_folds(data.labels, data.groups) if fold_of_row is None else fold_of_row
    x = data.x[:, list(idx)]
    p = np.full(len(data), math.nan, dtype=np.float64)
    results: list[FoldResult] = []
    for k in range(N_SPLITS):
        test = np.flatnonzero(folds == k)
        train = np.flatnonzero(folds != k)
        model, best = fit_with_early_stopping(x[train], data.labels[train], data.groups[train])
        p[test] = predict_deepfake(model, x[test])
        counts = Counter(int(v) for v in data.labels[test])
        results.append(
            FoldResult(
                fold=k,
                n_train=int(train.size),
                n_test=int(test.size),
                test_counts={0: counts[0], 1: counts[1]},
                best_iteration=best,
                metrics=fold_metrics(data.labels[test], p[test]),
            )
        )
    return CVResult(results, folds, p, idx)


def final_n_estimators(cv: CVResult) -> int:
    """Median over folds of (best iteration + 1), the tree count of the final model (AC 5).
    With an even number of folds the median is rounded half to even."""
    return round(statistics.median([f.best_iteration + 1 for f in cv.folds]))


def train_final(data: TrainingData, n_estimators: int) -> xgb.XGBClassifier:
    """All ``ok`` rows, paper settings, ``n_estimators`` trees, no early stopping."""
    model = new_classifier(n_estimators=n_estimators)
    model.fit(data.x, data.labels, verbose=False)
    # Feature names travel inside the booster file, so a reader can check the column order.
    model.get_booster().feature_names = list(features.FEATURE_NAMES)
    return model


def gain_importance(model: xgb.XGBClassifier) -> dict[str, float]:
    """Average gain per split for each of the 9 features, normalised to sum 1 (AC 8).

    A feature never used in a split gets 0. All zeros if the model has no splits at all.
    """
    scores = model.get_booster().get_score(importance_type="gain")
    raw: dict[str, float] = {}
    for name in features.FEATURE_NAMES:
        score = scores.get(name, 0.0)
        # get_score returns one float per feature for a single-output model.
        if not isinstance(score, float | int):
            raise TypeError(f"unexpected importance for {name}: {score!r}")
        raw[name] = float(score)
    total = sum(raw.values())
    return {name: (v / total if total > 0 else 0.0) for name, v in raw.items()}


# --------------------------------------------------------------------------------------------
# Model files (feature-spec §5)


def build_meta(
    data: TrainingData, model: xgb.XGBClassifier, n_estimators: int, cv: CVResult
) -> dict[str, Any]:
    return {
        "spec_version": SPEC_VERSION,
        "feature_names": list(features.FEATURE_NAMES),
        "model_sha256": data.model_sha256,
        "feature_table_sha256": data.feature_table_sha256,
        "xgboost_version": xgb.__version__,
        "params": {**PARAMS, "n_estimators": n_estimators},
        "n_estimators": int(model.get_booster().num_boosted_rounds()),
        "n_train": data.n_per_subset(),
        "threshold": THRESHOLD,
        "cv_summary": cv.summary(),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


META_KEYS: tuple[str, ...] = (
    "spec_version",
    "feature_names",
    "model_sha256",
    "feature_table_sha256",
    "xgboost_version",
    "params",
    "n_estimators",
    "n_train",
    "threshold",
    "cv_summary",
    "trained_at",
)
"""Keys of the meta file, feature-spec §5 order."""


def save_model(model: xgb.XGBClassifier, meta: Mapping[str, Any], models_dir: Path) -> Path:
    """Write ``detector_v<SPEC>.json`` (booster) and ``.meta.json``; returns the model path.

    Both files are written under a temporary name and renamed, so a crash never leaves a
    booster next to a meta file from another run.
    """
    missing = [k for k in META_KEYS if k not in meta]
    if missing:
        raise ValueError(f"model meta is missing keys: {', '.join(missing)}")
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / MODEL_FILE
    meta_path = models_dir / META_FILE
    tmp_model = models_dir / (MODEL_FILE + ".tmp.json")  # xgboost picks the format by suffix
    tmp_meta = models_dir / (META_FILE + ".tmp")
    try:
        model.get_booster().save_model(tmp_model)
        tmp_meta.write_text(
            json.dumps({k: meta[k] for k in META_KEYS}, indent=2) + "\n", encoding="utf-8"
        )
        tmp_model.replace(model_path)
        tmp_meta.replace(meta_path)
    finally:
        tmp_model.unlink(missing_ok=True)
        tmp_meta.unlink(missing_ok=True)
    return model_path


def load_model(
    models_dir: Path,
    *,
    spec_version: int = SPEC_VERSION,
    feature_names: Sequence[str] = features.FEATURE_NAMES,
    model_sha256: str = weights.BUFFALO_L_SHA256,
) -> tuple[xgb.Booster, dict[str, Any]]:
    """Load the booster and its meta; refuse a model built for other features (feature-spec §5).

    The keyword arguments default to the running code's values; tests pass others.
    """
    meta_path = models_dir / META_FILE
    model_path = models_dir / MODEL_FILE
    if not meta_path.is_file() or not model_path.is_file():
        raise ModelMismatchError(
            f"no trained model ({MODEL_FILE} and {META_FILE}) in the models folder; "
            "run `python -m deepfake_detector.train` first"
        )
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelMismatchError(f"{META_FILE} is not valid JSON") from exc
    if not isinstance(meta, dict):
        raise ModelMismatchError(f"{META_FILE} must hold a JSON object")
    missing = [k for k in META_KEYS if k not in meta]
    if missing:
        raise ModelMismatchError(f"{META_FILE} is missing keys: {', '.join(missing)}")
    if meta["spec_version"] != spec_version:
        raise ModelMismatchError(
            f"model was trained for spec_version {meta['spec_version']!r}, "
            f"this code uses {spec_version}; retrain the model"
        )
    if meta["feature_names"] != list(feature_names):
        raise ModelMismatchError(
            "model feature_names differ from feature-spec §3 (names or order); retrain the model"
        )
    if meta["model_sha256"] != model_sha256:
        raise ModelMismatchError(
            "model was trained on embeddings from another face model (model_sha256 differs "
            "from feature-spec §6); retrain the model"
        )
    booster = xgb.Booster()
    booster.load_model(model_path)
    if booster.feature_names is not None and list(booster.feature_names) != list(feature_names):
        raise ModelMismatchError("booster feature names differ from its meta file")
    return booster, meta


def predict_booster(booster: xgb.Booster, x: NDArray[np.float64]) -> NDArray[np.float64]:
    """P(deepfake) per row of ``x`` (n x 9, §3 order) from a loaded booster."""
    matrix = xgb.DMatrix(x, feature_names=booster.feature_names)
    return np.asarray(booster.predict(matrix), dtype=np.float64)
