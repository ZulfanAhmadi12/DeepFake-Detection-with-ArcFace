"""Grouped CV, final model and model files on synthetic feature tables (plan 003 AC 1-5, 8, 11)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from deepfake_detector import SPEC_VERSION, features, training

from .conftest import SHA, write_feature_table


def load(path: Path) -> training.TrainingData:
    return training.load_table(path, SHA)


@pytest.fixture
def separable(tmp_path: Path) -> training.TrainingData:
    return load(write_feature_table(tmp_path / "t.csv", 40, chains=6, not_ok=2))


# --- table -----------------------------------------------------------------------------------


def test_load_keeps_ok_rows_and_counts_excluded(tmp_path: Path) -> None:
    data = load(write_feature_table(tmp_path / "t.csv", 10, not_ok=3))
    assert len(data) == 17
    assert data.excluded == {
        features.STATUS_NOT_ENOUGH_FRAMES: 3,
        features.STATUS_DEGENERATE: 0,
        features.STATUS_MISSING_CACHE: 0,
    }
    assert data.n_per_subset() == {"original": 7, "Deepfakes": 10}
    assert data.x.shape == (17, 9)
    assert len(data.feature_table_sha256) == 64
    assert data.model_sha256 == SHA


def test_wrong_spec_version_is_refused(tmp_path: Path) -> None:
    path = write_feature_table(tmp_path / "t.csv", 5, spec_version=0)
    with pytest.raises(training.TableError, match="spec_version"):
        load(path)


def test_missing_table_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(training.TableError, match="not found"):
        load(tmp_path / "absent.csv")


def test_table_from_another_face_model_is_refused(tmp_path: Path) -> None:
    path = write_feature_table(tmp_path / "t.csv", 5, sha="d" * 64)
    with pytest.raises(training.TableError, match="model_sha256"):
        load(path)


def test_table_without_ok_rows_is_refused(tmp_path: Path) -> None:
    path = write_feature_table(tmp_path / "t.csv", 3, not_ok=3)
    # Fakes are still ok here; drop them by writing only originals.
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(
        "\n".join(ln for ln in lines if ",original," in ln or ln.startswith("video_id")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(training.TableError, match="no rows with status ok"):
        load(path)


# --- splits ----------------------------------------------------------------------------------


def test_every_row_tested_once_and_no_group_leaks(separable: training.TrainingData) -> None:
    fold = training.outer_folds(separable.labels, separable.groups)
    assert set(np.unique(fold)) == set(range(training.N_SPLITS))
    for g in np.unique(separable.groups):
        assert np.unique(fold[separable.groups == g]).size == 1
    # Chains (pairs 0-6 linked through their sources) form one group of 14 videos.
    assert np.bincount(separable.groups).max() == 14
    # Identity view: no identity ID is tested in two folds.
    folds_of_id: dict[str, set[int]] = {}
    for ids, k in zip(separable.identities, fold, strict=True):
        for i in ids.split(";"):
            folds_of_id.setdefault(i, set()).add(int(k))
    assert all(len(ks) == 1 for ks in folds_of_id.values())


def test_leak_check_raises() -> None:
    with pytest.raises(AssertionError, match="group 1"):
        training.check_no_group_leakage(np.array([0, 0, 1, 2]), np.array([0, 0, 1, 1]))


def test_inner_split_is_grouped_and_about_a_fifth(separable: training.TrainingData) -> None:
    fit, val = training.inner_split(separable.labels, separable.groups)
    assert set(separable.groups[fit]).isdisjoint(separable.groups[val])
    assert 0.1 < val.size / len(separable) < 0.35
    assert set(separable.labels[val]) == {0, 1}


# --- CV and metrics --------------------------------------------------------------------------


def test_separable_table_scores_near_one(separable: training.TrainingData) -> None:
    cv = training.cross_validate(separable)
    summary = cv.summary()
    assert summary["accuracy"]["mean"] >= 0.95
    assert summary["roc_auc"]["mean"] >= 0.95
    assert not np.isnan(cv.p_deepfake).any()
    assert cv.confusion(separable.labels).sum() == len(separable)
    for f in cv.folds:
        assert f.n_train + f.n_test == len(separable)
        assert f.test_counts[0] > 0 and f.test_counts[1] > 0


def test_shuffled_labels_score_near_chance(tmp_path: Path) -> None:
    data = load(write_feature_table(tmp_path / "t.csv", 100, shuffle_labels=True, seed=3))
    accuracy = training.cross_validate(data).summary()["accuracy"]["mean"]
    assert 0.35 < accuracy < 0.65


def test_cv_is_deterministic(separable: training.TrainingData) -> None:
    a, b = training.cross_validate(separable), training.cross_validate(separable)
    assert np.array_equal(a.fold_of_row, b.fold_of_row)
    assert np.array_equal(a.p_deepfake, b.p_deepfake)
    assert a.summary() == b.summary()


def test_one_feature_subset_trains(separable: training.TrainingData) -> None:
    cv = training.cross_validate(separable, feature_idx=[0])
    assert cv.feature_idx == (0,)
    with pytest.raises(ValueError, match="at least one"):
        training.cross_validate(separable, feature_idx=[])


def test_fold_metrics_known_values() -> None:
    labels = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.7, 0.4])
    m = training.fold_metrics(labels, p)
    assert m["accuracy"] == 0.5
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["roc_auc"] == 0.75
    assert np.isnan(training.fold_metrics(np.array([1, 1]), np.array([0.2, 0.9]))["roc_auc"])


# --- final model -----------------------------------------------------------------------------


def _cv_with_best(best: list[int]) -> training.CVResult:
    folds = [
        training.FoldResult(k, 1, 1, {0: 1, 1: 1}, b, dict.fromkeys(training.METRICS, 0.5))
        for k, b in enumerate(best)
    ]
    return training.CVResult(folds, np.zeros(1, dtype=np.int64), np.zeros(1), (0,))


def test_final_tree_count_is_median_best_iteration_plus_one() -> None:
    assert training.final_n_estimators(_cv_with_best([3, 9, 0, 20, 5])) == 6
    # Early stopping at iteration 0 in every fold still gives one tree.
    assert training.final_n_estimators(_cv_with_best([0, 0, 0, 0, 0])) == 1


def test_final_model_with_one_tree(separable: training.TrainingData) -> None:
    model = training.train_final(separable, 1)
    assert model.get_booster().num_boosted_rounds() == 1


def test_gain_importance_covers_all_features(separable: training.TrainingData) -> None:
    imp = training.gain_importance(training.train_final(separable, 20))
    assert list(imp) == list(features.FEATURE_NAMES)
    assert sum(imp.values()) == pytest.approx(1.0)
    assert all(v >= 0 for v in imp.values())


# --- model files -----------------------------------------------------------------------------


@pytest.fixture
def saved(separable: training.TrainingData, tmp_path: Path) -> tuple[Path, object]:
    cv = training.cross_validate(separable)
    n = training.final_n_estimators(cv)
    model = training.train_final(separable, n)
    meta = training.build_meta(separable, model, n, cv)
    models_dir = tmp_path / "models"
    training.save_model(model, meta, models_dir)
    return models_dir, model


def test_meta_has_every_spec_key(
    saved: tuple[Path, object], separable: training.TrainingData
) -> None:
    models_dir, _ = saved
    meta = json.loads((models_dir / training.META_FILE).read_text(encoding="utf-8"))
    assert list(meta) == list(training.META_KEYS)
    assert meta["spec_version"] == SPEC_VERSION
    assert meta["feature_names"] == list(features.FEATURE_NAMES)
    assert meta["model_sha256"] == SHA
    assert meta["n_train"] == {"original": 38, "Deepfakes": 40}
    assert meta["threshold"] == 0.5
    assert meta["params"]["n_estimators"] == meta["n_estimators"]
    assert meta["params"]["tree_method"] == "hist"
    assert set(meta["cv_summary"]) == set(training.METRICS)
    assert meta["feature_table_sha256"] == separable.feature_table_sha256
    assert meta["trained_at"].endswith("+00:00")
    assert not list(models_dir.glob("*.tmp*"))


def test_loaded_model_predicts_like_the_trained_one(
    saved: tuple[Path, object], separable: training.TrainingData
) -> None:
    models_dir, model = saved
    booster, _meta = training.load_model(models_dir, model_sha256=SHA)
    assert booster.feature_names == list(features.FEATURE_NAMES)
    x = separable.x[:3]
    assert np.array_equal(
        training.predict_booster(booster, x),
        training.predict_deepfake(model, x),  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("spec_version", 0, "spec_version"),
        ("feature_names", ["mean", "VARIANCE", *features.FEATURE_NAMES[2:]], "feature_names"),
        ("feature_names", list(reversed(features.FEATURE_NAMES)), "feature_names"),
        ("model_sha256", "e" * 64, "model_sha256"),
    ],
)
def test_loader_refuses_mismatched_meta(
    saved: tuple[Path, object], key: str, value: object, match: str
) -> None:
    models_dir, _ = saved
    meta_path = models_dir / training.META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta[key] = value
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(training.ModelMismatchError, match=match):
        training.load_model(models_dir, model_sha256=SHA)


def test_loader_refuses_running_code_mismatch(saved: tuple[Path, object]) -> None:
    models_dir, _ = saved
    # The table was built with the test SHA, not the real buffalo_l hash: the default refuses.
    with pytest.raises(training.ModelMismatchError, match="model_sha256"):
        training.load_model(models_dir)


def test_loader_refuses_missing_files_and_keys(saved: tuple[Path, object], tmp_path: Path) -> None:
    models_dir, _ = saved
    with pytest.raises(training.ModelMismatchError, match="no trained model"):
        training.load_model(tmp_path / "empty", model_sha256=SHA)
    meta_path = models_dir / training.META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    del meta["cv_summary"]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(training.ModelMismatchError, match="cv_summary"):
        training.load_model(models_dir, model_sha256=SHA)
    meta_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(training.ModelMismatchError, match="not valid JSON"):
        training.load_model(models_dir, model_sha256=SHA)


def test_save_refuses_incomplete_meta(separable: training.TrainingData, tmp_path: Path) -> None:
    model = training.train_final(separable, 2)
    with pytest.raises(ValueError, match="trained_at"):
        training.save_model(model, {k: 0 for k in training.META_KEYS[:-1]}, tmp_path)


def test_model_file_is_identical_across_runs(
    separable: training.TrainingData, tmp_path: Path
) -> None:
    for name in ("a", "b"):
        training.save_model(
            training.train_final(separable, 15),
            dict.fromkeys(training.META_KEYS, 0),
            tmp_path / name,
        )
    assert (tmp_path / "a" / training.MODEL_FILE).read_bytes() == (
        tmp_path / "b" / training.MODEL_FILE
    ).read_bytes()
