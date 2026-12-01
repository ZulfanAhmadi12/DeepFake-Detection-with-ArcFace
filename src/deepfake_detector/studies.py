"""Learning curve and feature-combination study (plan 003 AC 6-7; paper Table 3).

Both reuse the outer folds and the early-stopping fit of ``training``, so their numbers are
comparable with the main cross-validation.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from . import features, training
from .training import N_SPLITS, TrainingData

FRACTIONS: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)
CURVE_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)


# --------------------------------------------------------------------------------------------
# Learning curve


@dataclass(frozen=True)
class CurveRun:
    fold: int
    fraction: float
    seed: int
    n_train: int  # training videos actually used
    accuracy: float
    f1: float


def subsample_groups(
    groups: NDArray[np.int64], labels: NDArray[np.int64], fraction: float, seed: int
) -> NDArray[np.int64]:
    """Row indices of a group-wise random subsample holding ``fraction`` of the groups.

    Whole groups are drawn, so no identity is split. Groups are stratified by the labels they
    hold (both real and fake, only real, only fake): each kind contributes the same fraction
    (at least one group), keeping the class balance close to the full training fold.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    rng = np.random.default_rng(seed)
    kinds: dict[tuple[int, ...], list[int]] = {}
    for g in np.unique(groups):
        kind = tuple(int(v) for v in np.unique(labels[groups == g]))
        kinds.setdefault(kind, []).append(int(g))
    chosen: list[int] = []
    for kind in sorted(kinds):
        members = kinds[kind]
        n = max(1, round(fraction * len(members)))
        chosen.extend(int(g) for g in rng.choice(members, size=n, replace=False))
    return np.flatnonzero(np.isin(groups, chosen)).astype(np.int64)


def learning_curve(
    data: TrainingData,
    fold_of_row: NDArray[np.int64],
    fractions: Sequence[float] = FRACTIONS,
    seeds: Sequence[int] = CURVE_SEEDS,
) -> list[CurveRun]:
    """Per outer fold, fraction and seed: train on that share of the fold's training groups
    (early stopping as in the main CV) and score on the fold's full test set (AC 6).

    At fraction 1.0 every draw is the whole training fold, i.e. the same model, so it runs once
    per fold (seed recorded as the first seed); that run equals the main CV's fold model.
    """
    runs: list[CurveRun] = []
    for k in range(N_SPLITS):
        train = np.flatnonzero(fold_of_row != k)
        test = np.flatnonzero(fold_of_row == k)
        for fraction in fractions:
            for seed in seeds[:1] if fraction == 1.0 else seeds:
                # Seed depends on the fold too, so folds do not share one draw pattern.
                rows = train[
                    subsample_groups(
                        data.groups[train], data.labels[train], fraction, seed * 100 + k
                    )
                ]
                model, _best = training.fit_with_early_stopping(
                    data.x[rows], data.labels[rows], data.groups[rows]
                )
                metrics = training.fold_metrics(
                    data.labels[test], training.predict_deepfake(model, data.x[test])
                )
                runs.append(
                    CurveRun(k, fraction, seed, int(rows.size), metrics["accuracy"], metrics["f1"])
                )
    return runs


@dataclass(frozen=True)
class CurvePoint:
    fraction: float
    n_train_mean: float
    accuracy_mean: float
    accuracy_std: float
    f1_mean: float
    f1_std: float
    n_runs: int  # training runs behind the point (folds x draws)
    n_folds: int  # the std is taken over this many per-fold means


def summarise_curve(runs: Sequence[CurveRun]) -> list[CurvePoint]:
    """Per fraction: average the draws within each fold first, then take the mean and the
    sample std (ddof = 1) over the per-fold means. The band thus shows fold-to-fold spread,
    on the same footing as the main CV table (the 100 % point equals it exactly)."""
    points: list[CurvePoint] = []
    for fraction in sorted({r.fraction for r in runs}):
        sel = [r for r in runs if r.fraction == fraction]
        folds = sorted({r.fold for r in sel})
        acc = np.array([np.mean([r.accuracy for r in sel if r.fold == k]) for k in folds])
        f1 = np.array([np.mean([r.f1 for r in sel if r.fold == k]) for k in folds])
        ddof = 1 if len(folds) > 1 else 0
        points.append(
            CurvePoint(
                fraction=fraction,
                n_train_mean=float(np.mean([r.n_train for r in sel])),
                accuracy_mean=float(acc.mean()),
                accuracy_std=float(acc.std(ddof=ddof)),
                f1_mean=float(f1.mean()),
                f1_std=float(f1.std(ddof=ddof)),
                n_runs=len(sel),
                n_folds=len(folds),
            )
        )
    return points


# --------------------------------------------------------------------------------------------
# Feature-combination study


@dataclass(frozen=True)
class SubsetResult:
    rank: int  # 1 = highest mean accuracy
    feature_idx: tuple[int, ...]
    accuracy_mean: float
    accuracy_std: float
    f1_mean: float

    @property
    def names(self) -> list[str]:
        return [features.FEATURE_NAMES[i] for i in self.feature_idx]


def all_subsets(n_features: int) -> list[tuple[int, ...]]:
    """Every non-empty subset of ``range(n_features)``: by size, then lexicographic."""
    return [
        combo
        for size in range(1, n_features + 1)
        for combo in itertools.combinations(range(n_features), size)
    ]


def subset_study(
    data: TrainingData,
    fold_of_row: NDArray[np.int64],
    feature_pool: Sequence[int] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[SubsetResult]:
    """Mean CV accuracy of every non-empty feature subset (2^9 - 1 = 511 for all 9), ranked.

    Ties are broken by fewer features, then feature order, so the ranking is deterministic.
    ``feature_pool`` limits the study to some features (tests use 3 → 7 subsets).
    """
    pool = (
        tuple(range(len(features.FEATURE_NAMES))) if feature_pool is None else tuple(feature_pool)
    )
    combos = [tuple(pool[i] for i in c) for c in all_subsets(len(pool))]
    scored: list[tuple[tuple[int, ...], float, float, float]] = []
    for n, combo in enumerate(combos, start=1):
        summary = training.cross_validate(data, combo, fold_of_row).summary()
        scored.append(
            (combo, summary["accuracy"]["mean"], summary["accuracy"]["std"], summary["f1"]["mean"])
        )
        if progress is not None:
            progress(n, len(combos))
    scored.sort(key=lambda s: (-s[1], len(s[0]), s[0]))
    return [
        SubsetResult(rank, combo, acc, acc_std, f1)
        for rank, (combo, acc, acc_std, f1) in enumerate(scored, start=1)
    ]
