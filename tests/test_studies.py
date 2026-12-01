"""Learning curve and feature-subset study on synthetic tables (plan 003 AC 6-7)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from deepfake_detector import studies, training

from .conftest import SHA, write_feature_table


@pytest.fixture
def data(tmp_path: Path) -> training.TrainingData:
    return training.load_table(write_feature_table(tmp_path / "t.csv", 40, chains=4), SHA)


def test_subsample_takes_whole_groups_of_every_kind() -> None:
    # Groups 0-9 hold both labels, 10-11 only fakes (their original was excluded).
    groups = np.array([g for g in range(10) for _ in (0, 1)] + [10, 11])
    labels = np.array([lab for _ in range(10) for lab in (0, 1)] + [1, 1])
    rows = studies.subsample_groups(groups, labels, 0.4, seed=7)
    chosen = set(groups[rows].tolist())
    for g in chosen:  # whole groups only
        assert set(rows.tolist()) >= set(np.flatnonzero(groups == g).tolist())
    assert len(chosen & set(range(10))) == 4  # 40 % of 10 mixed groups
    assert len(chosen & {10, 11}) == 1  # 40 % of 2, at least 1
    assert np.array_equal(rows, studies.subsample_groups(groups, labels, 0.4, seed=7))
    assert studies.subsample_groups(groups, labels, 1.0, seed=0).size == groups.size


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
def test_subsample_rejects_bad_fraction(bad: float) -> None:
    with pytest.raises(ValueError, match="fraction"):
        studies.subsample_groups(np.array([0, 1]), np.array([0, 1]), bad, seed=0)


def test_learning_curve_runs_and_summary(data: training.TrainingData) -> None:
    folds = training.outer_folds(data.labels, data.groups)
    runs = studies.learning_curve(data, folds, fractions=(0.5, 1.0), seeds=(0, 1))
    assert len(runs) == training.N_SPLITS * 2 * 2
    points = studies.summarise_curve(runs)
    assert [p.fraction for p in points] == [0.5, 1.0]
    assert points[0].n_train_mean < points[1].n_train_mean
    assert all(p.n_runs == 10 for p in points)
    # 100 % of the groups is the outer training fold itself, for every seed.
    full = [r for r in runs if r.fraction == 1.0]
    for r in full:
        assert r.n_train == int(np.count_nonzero(folds != r.fold))
    assert points[1].accuracy_mean > 0.9


def test_all_subsets_counts() -> None:
    assert len(studies.all_subsets(3)) == 7
    subsets = studies.all_subsets(9)
    assert len(subsets) == 511
    assert len(set(subsets)) == 511
    assert subsets[0] == (0,)
    assert subsets[-1] == tuple(range(9))


def test_subset_study_on_three_features(data: training.TrainingData) -> None:
    folds = training.outer_folds(data.labels, data.groups)
    seen: list[int] = []
    results = studies.subset_study(
        data, folds, feature_pool=(0, 4, 8), progress=lambda n, _t: seen.append(n)
    )
    assert seen == list(range(1, 8))
    assert [r.rank for r in results] == list(range(1, 8))
    assert {r.feature_idx for r in results} == {(0,), (4,), (8,), (0, 4), (0, 8), (4, 8), (0, 4, 8)}
    accs = [r.accuracy_mean for r in results]
    assert accs == sorted(accs, reverse=True)
    assert results[0].names[0] in ("mean", "p25", "kurt_var_ratio")
    again = studies.subset_study(data, folds, feature_pool=(0, 4, 8))
    assert results == again  # deterministic ranking
