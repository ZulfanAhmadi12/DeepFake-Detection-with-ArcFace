"""Report figures F1-F3 from a synthetic feature table and cache (smoke + pair selection)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from deepfake_detector import featurize, figures

from .conftest import SHA, Dataset, unit_rows, write_cache, write_manifest


@pytest.fixture
def table(dataset: Dataset, tmp_path: Path) -> Path:
    manifest, emb = dataset
    out = tmp_path / "features.csv"
    featurize.write_table(out, featurize.build_table(featurize.read_videos(manifest), emb, SHA))
    return out


def three_pairs(tmp_path: Path) -> tuple[Path, Path]:
    """Pair 027's fake has a much wider similarity spread than pair 006's or 025's."""
    emb = tmp_path / "emb3"
    for pair, source, seed in [("006", "002", 1), ("025", "067", 3), ("027", "009", 5)]:
        write_cache(emb, "original", pair, unit_rows(60, seed))
        write_cache(emb, "Deepfakes", f"{pair}_{source}", unit_rows(60, seed + 1))
    # A fake mixing two identities: a second bump of low similarities, larger variance.
    mixed = unit_rows(60, 20)
    other = np.random.default_rng(21).normal(size=(30, 512))
    other[:, :256] += 3.0  # a second "identity": offset only in half of the dimensions
    mixed[30:] = (other / np.linalg.norm(other, axis=1, keepdims=True)).astype(np.float32)
    write_cache(emb, "Deepfakes", "027_009", mixed)
    manifest = write_manifest(tmp_path, [("006", "002"), ("025", "067"), ("027", "009")])
    out = tmp_path / "features3.csv"
    featurize.write_table(out, featurize.build_table(featurize.read_videos(manifest), emb, SHA))
    return out, emb


def test_main_writes_three_figures_with_csv(dataset: Dataset, table: Path, tmp_path: Path) -> None:
    out = tmp_path / "figs"
    code = figures.main(
        ["--features", str(table), "--cache-dir", str(dataset[1]), "--out", str(out)]
    )
    assert code == 0
    for stem in ("f1_similarity_histograms", "f2_feature_comparison", "f3_data_quality"):
        png, side = out / f"{stem}.png", out / f"{stem}.csv"
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        with side.open(newline="", encoding="utf-8") as fh:
            assert len(list(csv.DictReader(fh))) > 0


def test_f1_table_shares_sum_to_100_with_below_range_bin(
    dataset: Dataset, table: Path, tmp_path: Path
) -> None:
    out = tmp_path / "figs"
    figures.main(["--features", str(table), "--cache-dir", str(dataset[1]), "--out", str(out)])
    with (out / "f1_similarity_histograms.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for video in {r["video_id"] for r in rows}:
        mine = [r for r in rows if r["video_id"] == video]
        assert mine[0]["bin_left"] == "" and mine[0]["bin_right"] == "0.4"  # "< 0.4" bin
        assert len(mine) == 1 + 60
        assert sum(float(r["share_pct"]) for r in mine) == pytest.approx(100.0)


def test_default_pairs_have_largest_variance_difference(tmp_path: Path) -> None:
    table, _ = three_pairs(tmp_path)
    rows = featurize.read_table(table)
    chosen = figures.select_pairs(rows, None)
    assert chosen[0] == "027" and len(chosen) == 2


def test_requested_pairs_are_used(dataset: Dataset, table: Path) -> None:
    assert figures.select_pairs(featurize.read_table(table), ["025", "006"]) == ["025", "006"]


def test_requested_pair_not_ok_is_rejected(dataset: Dataset, tmp_path: Path) -> None:
    manifest, emb = dataset
    write_cache(emb, "Deepfakes", "025_067", unit_rows(10, 9))  # below MIN_VALID_FRAMES
    out = tmp_path / "t.csv"
    featurize.write_table(out, featurize.build_table(featurize.read_videos(manifest), emb, SHA))
    rows = featurize.read_table(out)
    with pytest.raises(ValueError, match="025"):
        figures.select_pairs(rows, ["006", "025"])
    with pytest.raises(ValueError, match="999"):
        figures.select_pairs(rows, ["006", "999"])


def test_main_reports_bad_pairs_as_error(
    dataset: Dataset, table: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = figures.main(
        [
            "--features",
            str(table),
            "--cache-dir",
            str(dataset[1]),
            "--out",
            str(tmp_path / "figs"),
            "--pairs",
            "006,999",
        ]
    )
    assert code == 1 and "999" in capsys.readouterr().err


def test_duplicate_requested_pair_is_rejected(dataset: Dataset, table: Path) -> None:
    with pytest.raises(ValueError, match="006"):
        figures.select_pairs(featurize.read_table(table), ["006", "006"])


def test_cache_changed_since_featurize_is_an_error(
    dataset: Dataset, table: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, emb = dataset
    write_cache(emb, "original", "006", unit_rows(60, 1), sha="d" * 64)  # re-extracted
    args = ["--features", str(table), "--cache-dir", str(emb), "--out", str(tmp_path / "figs")]
    code = figures.main([*args, "--pairs", "006,025"])
    err = capsys.readouterr().err
    assert code == 1 and "original/006" in err and "featurize" in err
