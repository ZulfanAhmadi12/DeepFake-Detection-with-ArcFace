"""The train CLI end to end on a synthetic table (plan 003 AC 4, 9-11)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from deepfake_detector import train, training

from .conftest import SHA, write_feature_table


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def args(tmp_path: Path, table: Path) -> list[str]:
    return [
        "--features",
        str(table),
        "--models-dir",
        str(tmp_path / "models"),
        "--results-dir",
        str(tmp_path / "results"),
        "--figures-dir",
        str(tmp_path / "figures"),
        "--quiet",
    ]


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("train")
    table = write_feature_table(tmp / "features.csv", 40, chains=4, not_ok=2)
    assert train.main(args(tmp, table), model_sha256=SHA, feature_pool=(0, 1, 2)) == 0
    return tmp


def test_writes_every_output(run: Path) -> None:
    results = {p.name for p in (run / "results").iterdir()}
    assert results == {
        train.F_DATASET,
        train.F_EXCLUDED,
        train.F_FOLDS,
        train.F_OOF,
        train.F_CV_FOLDS,
        train.F_CV_SUMMARY,
        train.F_CONFUSION,
        train.F_CURVE_RUNS,
        train.F_SUBSETS,
        train.F_REPORT,
    }
    figures = {p.name for p in (run / "figures").iterdir()}
    assert figures == {f"{f}.{ext}" for f in (train.F4, train.F5) for ext in ("png", "csv")}
    assert {p.name for p in (run / "models").iterdir()} == {
        training.MODEL_FILE,
        training.META_FILE,
    }


def test_oof_predictions(run: Path) -> None:
    oof = read(run / "results" / train.F_OOF)
    assert list(oof[0]) == ["video_id", "subset", "label", "fold", "p_deepfake"]
    assert len(oof) == 78  # 80 videos minus 2 not_enough_frames
    assert len({(r["subset"], r["video_id"]) for r in oof}) == 78
    assert {r["fold"] for r in oof} == {"0", "1", "2", "3", "4"}
    assert all(0.0 <= float(r["p_deepfake"]) <= 1.0 for r in oof)


def test_report_numbers_come_from_the_csvs(run: Path) -> None:
    report = (run / "results" / train.F_REPORT).read_text(encoding="utf-8")
    summary = {r["metric"]: r for r in read(run / "results" / train.F_CV_SUMMARY)}
    acc = summary["accuracy"]
    expected = f"| Accuracy | {100 * float(acc['mean']):.1f} ± {100 * float(acc['std']):.1f} |"
    assert expected in report
    for heading in (
        "## Dataset",
        "## Cross-validation",
        "## Comparison with the paper",
        "## Learning curve (F4)",
        "## Feature combinations (paper Table 3)",
        "## Final model and feature importance (F5)",
        "## Limitations",
    ):
        assert heading in report
    assert "| `not_enough_frames` | 2 |" in report
    assert "closest to the paper's 500-frame row" in report
    assert "**Reading: " in report
    # Review 003-r1 findings 2 and 4: settings and paper lengths come from the constants.
    assert f"seed {training.SEED})" in report
    assert f"early stopping ({training.EARLY_STOPPING_ROUNDS} rounds)" in report
    assert "20-100 % of its training groups" in report
    assert "at most -1 as falling" in report
    assert "89.5 % accuracy at 500 frames and 96.2 % at 4000 frames" in report
    assert "~2000" not in report
    subsets = read(run / "results" / train.F_SUBSETS)
    assert len(subsets) == 7
    top = subsets[0]["features"].replace(";", ", ")
    assert f"| 1 | {top} |" in report
    meta = json.loads((run / "models" / training.META_FILE).read_text(encoding="utf-8"))
    assert f"with {meta['n_estimators']} trees" in report
    assert str(run.as_posix()) not in report  # links are relative to the report
    assert "](../figures/f4_learning_curve.png)" in report


def test_figure_csvs(run: Path) -> None:
    curve = read(run / "figures" / f"{train.F4}.csv")
    assert [float(r["fraction"]) for r in curve] == [0.2, 0.4, 0.6, 0.8, 1.0]
    assert [int(r["n_runs"]) for r in curve] == [25, 25, 25, 25, 5]
    assert all(int(r["n_folds"]) == 5 for r in curve)
    # Review 003-r1 finding 1: the 100 % point equals the CV table.
    summary = {r["metric"]: r for r in read(run / "results" / train.F_CV_SUMMARY)}
    for metric in ("accuracy", "f1"):
        assert curve[-1][f"{metric}_mean"] == summary[metric]["mean"]
        assert curve[-1][f"{metric}_std"] == summary[metric]["std"]
    importance = read(run / "figures" / f"{train.F5}.csv")
    assert len(importance) == 9
    shares = [float(r["gain_share"]) for r in importance]
    assert shares == sorted(shares, reverse=True)
    assert sum(shares) == pytest.approx(1.0)


def test_folds_csv_has_no_group_in_two_folds(run: Path) -> None:
    rows = read(run / "results" / train.F_FOLDS)
    folds_of_group: dict[str, set[str]] = {}
    for r in rows:
        folds_of_group.setdefault(r["group"], set()).add(r["fold"])
    assert all(len(f) == 1 for f in folds_of_group.values())


def test_wrong_spec_version_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    table = write_feature_table(tmp_path / "features.csv", 10, spec_version=0)
    assert train.main(args(tmp_path, table), model_sha256=SHA, feature_pool=(0,)) == 1
    assert "spec_version" in capsys.readouterr().err
    for folder in ("models", "results", "figures"):
        assert not (tmp_path / folder).exists()


def test_missing_table_is_a_clear_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert train.main(args(tmp_path, tmp_path / "absent.csv"), model_sha256=SHA) == 1
    err = capsys.readouterr().err
    assert "not found" in err
    assert str(tmp_path) not in err  # no full paths in messages
