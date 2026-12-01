"""Feature table over a synthetic manifest and cache (feature-spec §7)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from deepfake_detector import SPEC_VERSION, cache, features, featurize
from deepfake_detector.filters import MIN_VALID_FRAMES

from .conftest import SHA, Dataset, unit_rows, write_cache, write_manifest

EXPECTED_COLUMNS = [
    "video_id",
    "subset",
    "pair_id",
    "identities",
    "label",
    "total_frames",
    "n_valid",
    "n_pairs",
    "status",
    *features.FEATURE_NAMES,
    "spec_version",
    "model_sha256",
]


def run_table(manifest: Path, emb: Path) -> list[featurize.FeatureRow]:
    return featurize.build_table(featurize.read_videos(manifest), emb, SHA)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_read_videos_order_and_identities(dataset: Dataset) -> None:
    videos = featurize.read_videos(dataset[0])
    assert [(v.video_id, v.subset, v.pair_id, v.identities, v.label) for v in videos] == [
        ("006", "original", "006", "006", 0),
        ("006_002", "Deepfakes", "006", "006;002", 1),
        ("025", "original", "025", "025", 0),
        ("025_067", "Deepfakes", "025", "025;067", 1),
    ]


def test_read_videos_requires_source_id(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "pair_id,original_path,fake_path\n006,original/006.mp4,Deepfakes/006_002.mp4\n"
    )
    with pytest.raises(ValueError, match="source_id"):
        featurize.read_videos(manifest)


def test_written_table_columns_rows_and_values(dataset: Dataset, tmp_path: Path) -> None:
    manifest, emb = dataset
    out = tmp_path / "features.csv"
    featurize.write_table(out, run_table(manifest, emb))
    with out.open(newline="", encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == EXPECTED_COLUMNS
    rows = read_csv(out)
    assert [r["video_id"] for r in rows] == ["006", "006_002", "025", "025_067"]
    first = rows[0]
    assert first["status"] == "ok" and first["label"] == "0"
    assert first["n_valid"] == "60" and first["total_frames"] == "65"
    assert first["n_pairs"] == str(60 * 59 // 2)
    assert first["spec_version"] == str(SPEC_VERSION) and first["model_sha256"] == SHA
    expected = features.compute_features(features.pairwise_similarities(unit_rows(60, 1))).values
    assert expected is not None
    # Floats are written with repr precision: parsing them back is exact.
    assert [float(first[name]) for name in features.FEATURE_NAMES] == expected.tolist()


def test_table_is_byte_identical_on_rerun(dataset: Dataset, tmp_path: Path) -> None:
    manifest, emb = dataset
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    featurize.write_table(a, run_table(manifest, emb))
    featurize.write_table(b, run_table(manifest, emb))
    assert a.read_bytes() == b.read_bytes()


def test_short_video_not_enough_frames(dataset: Dataset) -> None:
    manifest, emb = dataset
    write_cache(emb, "original", "006", unit_rows(MIN_VALID_FRAMES - 20, 5))
    row = run_table(manifest, emb)[0]
    assert row.status == features.STATUS_NOT_ENOUGH_FRAMES
    assert row.n_valid == MIN_VALID_FRAMES - 20 and row.values is None


def test_identical_embeddings_degenerate(dataset: Dataset) -> None:
    manifest, emb = dataset
    write_cache(emb, "Deepfakes", "006_002", np.repeat(unit_rows(1, 6), 60, axis=0))
    assert run_table(manifest, emb)[1].status == features.STATUS_DEGENERATE


def test_missing_and_stale_caches(dataset: Dataset) -> None:
    manifest, emb = dataset
    cache.cache_path(emb, "original", "025").unlink()
    write_cache(emb, "Deepfakes", "025_067", unit_rows(60, 7), sha="d" * 64)
    rows = run_table(manifest, emb)
    assert [r.status for r in rows] == ["ok", "ok", "missing_cache", "missing_cache"]
    assert rows[2].n_valid is None and rows[2].model_sha256 == ""


def test_corrupt_cache_names_video_and_run_continues(
    dataset: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest, emb = dataset
    path = cache.cache_path(emb, "original", "006")
    with np.load(path) as data:
        arrays = dict(data)
    arrays["embeddings"] = arrays["embeddings"] * np.float32(1.01)  # rows no longer unit length
    np.savez(path, **arrays)
    rows = run_table(manifest, emb)
    assert rows[0].status == features.STATUS_MISSING_CACHE
    assert [r.status for r in rows[1:]] == ["ok", "ok", "ok"]
    err = capsys.readouterr().err
    assert "original/006" in err and str(emb) not in err


def test_main_writes_table_and_prints_summary(
    dataset: Dataset, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest, emb = dataset
    cache.cache_path(emb, "Deepfakes", "025_067").unlink()
    out = tmp_path / "out" / "features.csv"
    code = featurize.main(
        ["--manifest", str(manifest), "--cache-dir", str(emb), "--out", str(out)], model_sha256=SHA
    )
    assert code == 0 and len(read_csv(out)) == 4
    printed = capsys.readouterr().out
    assert "ok: 3" in printed and "missing_cache: 1" in printed
    assert "original: median n_valid 65" in printed
    assert "Deepfakes: median n_valid 55" in printed
    assert "Deepfakes/025_067" in printed


def test_duplicate_video_rejected(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path, [("006", "002"), ("006", "002")])
    with pytest.raises(ValueError, match="duplicate"):
        featurize.read_videos(manifest)


def test_main_reports_unwritable_out_as_error(
    dataset: Dataset, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest, emb = dataset
    blocker = tmp_path / "blocker"
    blocker.write_text("not a folder", encoding="utf-8")
    code = featurize.main(
        ["--manifest", str(manifest), "--cache-dir", str(emb), "--out", str(blocker / "f.csv")],
        model_sha256=SHA,
    )
    err = capsys.readouterr().err
    assert code == 1 and err.startswith("error:") and str(tmp_path) not in err
