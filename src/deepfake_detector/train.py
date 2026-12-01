"""Train and evaluate the detector; write the results report (plan 003, R6-R8).

Usage::

    uv run python -m deepfake_detector.train

Reads ``data/features/features_v<SPEC_VERSION>.csv`` and writes

- ``reports/results/``: fold assignment, per-fold and summary metrics, confusion matrix,
  out-of-fold predictions, learning-curve runs, the 511-subset study, ``report.md``;
- ``reports/figures/``: F4 learning curve and F5 feature importance (PNG + CSV);
- ``models/detector/``: the final model and its meta file (feature-spec §5).

Everything is computed before the first file is written, so a bad table writes nothing.
Output holds dataset video IDs and aggregate numbers only.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import featurize, studies, training, weights
from .figures import DPI, GAP_PT, INK, INK_MUTED, STYLE, SURFACE
from .training import METRICS, CVResult, TrainingData

DEFAULT_RESULTS = Path("reports/results")
DEFAULT_FIGURES = Path("reports/figures")

# One series colour for F4-F5, validated with the dataviz validator (plan 003 AC 9).
# Blue/orange stay reserved for real/Deepfakes (plan 002).
VIOLET = "#6250d6"

# Paper, Table 1 rows 16-20 (FaceFusion, trained and evaluated on N frames) and Table 2 row 9
# ("All" generators). Read from the PDF page image, page 4 (plan 003 AC 10).
PAPER_TABLE1: tuple[tuple[int, float, float], ...] = (
    (4000, 0.962, 0.962),
    (3000, 0.961, 0.961),
    (2000, 0.947, 0.950),
    (1000, 0.922, 0.922),
    (500, 0.895, 0.893),
)
PAPER_TABLE2_ALL = (0.949, 0.949)
PAPER_REF_FRAMES = 500  # F4 reference line: Table 1 row 20
RISING_PP = 1.0  # learning-curve reading: last step ≥ +1 point = "still rising"
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC AUC",
}

# Result file names (reports/results/ unless noted).
F_FOLDS = "folds.csv"
F_CV_FOLDS = "cv_folds.csv"
F_CV_SUMMARY = "cv_summary.csv"
F_CONFUSION = "confusion_matrix.csv"
F_OOF = "oof_predictions.csv"
F_DATASET = "dataset_summary.csv"
F_EXCLUDED = "excluded_rows.csv"
F_CURVE_RUNS = "learning_curve_runs.csv"
F_SUBSETS = "feature_subsets.csv"
F_REPORT = "report.md"
ALL = "all"  # dataset_summary.csv row over both subsets
F4 = "f4_learning_curve"  # reports/figures/
F5 = "f5_feature_importance"  # reports/figures/


@dataclass(frozen=True)
class Results:
    data: TrainingData
    cv: CVResult
    n_estimators: int
    model: Any  # xgboost.XGBClassifier
    meta: dict[str, Any]
    importance: dict[str, float]
    curve_runs: list[studies.CurveRun]
    curve: list[studies.CurvePoint]
    subsets: list[studies.SubsetResult]


def _progress(n: int, total: int) -> None:
    if n % 50 == 0 or n == total:
        print(f"  feature subsets: {n}/{total}", flush=True)


def run_all(
    data: TrainingData, feature_pool: Sequence[int] | None = None, quiet: bool = False
) -> Results:
    """Every computation of plan 003, in memory."""
    folds = training.outer_folds(data.labels, data.groups)
    cv = training.cross_validate(data, fold_of_row=folds)
    n_estimators = training.final_n_estimators(cv)
    model = training.train_final(data, n_estimators)
    meta = training.build_meta(data, model, n_estimators, cv)
    if not quiet:
        s = cv.summary()
        print(
            "CV (5 grouped folds): "
            + ", ".join(
                f"{METRIC_LABELS[m]} {100 * s[m]['mean']:.1f} +/- {100 * s[m]['std']:.1f}"
                for m in METRICS
            )
        )
        print(f"Final model: {n_estimators} trees on {len(data)} videos")
        print("Learning curve ...", flush=True)
    runs = studies.learning_curve(data, folds)
    if not quiet:
        print("Feature-subset study ...", flush=True)
    subsets = studies.subset_study(data, folds, feature_pool, progress=None if quiet else _progress)
    return Results(
        data=data,
        cv=cv,
        n_estimators=n_estimators,
        model=model,
        meta=meta,
        importance=training.gain_importance(model),
        curve_runs=runs,
        curve=studies.summarise_curve(runs),
        subsets=subsets,
    )


# --------------------------------------------------------------------------------------------
# CSV files


def _cell(v: object) -> object:
    if v is None:
        return ""
    if isinstance(v, float | np.floating):
        return repr(float(v))
    return v


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow([_cell(v) for v in row])


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_results(r: Results, out: Path) -> None:
    d = r.data
    out.mkdir(parents=True, exist_ok=True)
    dataset_rows: list[list[object]] = []
    for subset in (*training.SUBSETS, ALL):
        rows = [i for i, s in enumerate(d.subsets) if subset in (s, ALL)]
        if rows:
            dataset_rows.append(
                [
                    subset,
                    len(rows),
                    float(statistics.median(d.total_frames[i] for i in rows)),
                    float(statistics.median(d.n_valid[i] for i in rows)),
                ]
            )
    write_csv(
        out / F_DATASET,
        ["subset", "ok_rows", "median_total_frames", "median_n_valid"],
        dataset_rows,
    )
    write_csv(out / F_EXCLUDED, ["status", "rows"], d.excluded.items())
    write_csv(
        out / F_FOLDS,
        ["video_id", "subset", "identities", "group", "label", "fold"],
        (
            [
                d.video_ids[i],
                d.subsets[i],
                d.identities[i],
                int(d.groups[i]),
                int(d.labels[i]),
                int(r.cv.fold_of_row[i]),
            ]
            for i in range(len(d))
        ),
    )
    write_csv(
        out / F_OOF,
        ["video_id", "subset", "label", "fold", "p_deepfake"],
        (
            [
                d.video_ids[i],
                d.subsets[i],
                int(d.labels[i]),
                int(r.cv.fold_of_row[i]),
                float(r.cv.p_deepfake[i]),
            ]
            for i in range(len(d))
        ),
    )
    write_csv(
        out / F_CV_FOLDS,
        [
            "fold",
            "n_train",
            "n_test",
            "n_test_original",
            "n_test_deepfake",
            "best_iteration",
            *METRICS,
        ],
        (
            [
                f.fold,
                f.n_train,
                f.n_test,
                f.test_counts[0],
                f.test_counts[1],
                f.best_iteration,
                *(f.metrics[m] for m in METRICS),
            ]
            for f in r.cv.folds
        ),
    )
    summary = r.cv.summary()
    write_csv(
        out / F_CV_SUMMARY,
        ["metric", "mean", "std"],
        ([m, summary[m]["mean"], summary[m]["std"]] for m in METRICS),
    )
    cm = r.cv.confusion(d.labels)
    write_csv(
        out / F_CONFUSION,
        ["true", "pred_original", "pred_deepfake"],
        (["original", int(cm[0, 0]), int(cm[0, 1])], ["deepfake", int(cm[1, 0]), int(cm[1, 1])]),
    )
    write_csv(
        out / F_CURVE_RUNS,
        ["fold", "fraction", "seed", "n_train", "accuracy", "f1"],
        ([c.fold, c.fraction, c.seed, c.n_train, c.accuracy, c.f1] for c in r.curve_runs),
    )
    write_csv(
        out / F_SUBSETS,
        ["rank", "n_features", "features", "accuracy_mean", "accuracy_std", "f1_mean"],
        (
            [
                s.rank,
                len(s.feature_idx),
                ";".join(s.names),
                s.accuracy_mean,
                s.accuracy_std,
                s.f1_mean,
            ]
            for s in r.subsets
        ),
    )


# --------------------------------------------------------------------------------------------
# Figures F4-F5


def figure_learning_curve(curve: Sequence[studies.CurvePoint], out: Path) -> None:
    """F4: accuracy and F1 against training videos, mean line with a ± 1 std band."""
    x = np.array([p.n_train_mean for p in curve])
    panels = (
        ("accuracy", "Accuracy", PAPER_TABLE1[-1][1]),
        ("f1", "F1", PAPER_TABLE1[-1][2]),
    )
    with rc_context(STYLE):
        fig = Figure(figsize=(8, 3.8), layout="constrained")
        axes = fig.subplots(1, 2, sharey=True)
        for ax, (key, label, paper) in zip(axes, panels, strict=True):
            mean = 100 * np.array([getattr(p, f"{key}_mean") for p in curve])
            std = 100 * np.array([getattr(p, f"{key}_std") for p in curve])
            ax.fill_between(x, mean - std, mean + std, color=VIOLET, alpha=0.18, linewidth=0)
            ax.plot(x, mean, color=VIOLET, linewidth=1.5, marker="o", markersize=3.5, zorder=3)
            ax.axhline(100 * paper, color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
            ax.annotate(
                f"paper, {PAPER_REF_FRAMES} frames ({100 * paper:.1f} %)",
                (x[0], 100 * paper),
                xytext=(0, 3),
                textcoords="offset points",
                va="bottom",
                ha="left",
                color=INK_MUTED,
                fontsize=7,
            )
            ax.set_title(label, loc="left")
            ax.set_xlabel("Training videos (count, mean over folds)")
            ax.set_ylabel(f"{label} on the test fold (%)")
        lows = [
            100 * (getattr(p, f"{k}_mean") - getattr(p, f"{k}_std"))
            for p in curve
            for k in ("accuracy", "f1")
        ]
        top = max(100.0, 100 * PAPER_TABLE1[-1][1] + 3)
        axes[0].set_ylim(max(0.0, min(lows) - 5), top)
        fig.suptitle(
            f"Learning curve: grouped {training.N_SPLITS}-fold CV, {len(studies.CURVE_SEEDS)} "
            "subsamples per fold and size below 100 %; band = ± 1 std over folds",
            x=0.01,
            ha="left",
            fontsize=10,
        )
        fig.legend(
            handles=[
                Line2D([], [], color=VIOLET, marker="o", markersize=3.5, label="mean"),
                Patch(facecolor=VIOLET, alpha=0.18, label="± 1 std over folds"),
                Line2D([], [], color=INK_MUTED, linestyle=(0, (4, 3)), label="paper reference"),
            ],
            loc="outside lower center",
            ncols=3,
        )
        fig.savefig(out / f"{F4}.png", dpi=DPI)
    write_csv(
        out / f"{F4}.csv",
        [
            "fraction",
            "n_train_mean",
            "accuracy_mean",
            "accuracy_std",
            "f1_mean",
            "f1_std",
            "n_runs",
            "n_folds",
        ],
        (
            [
                p.fraction,
                p.n_train_mean,
                p.accuracy_mean,
                p.accuracy_std,
                p.f1_mean,
                p.f1_std,
                p.n_runs,
                p.n_folds,
            ]
            for p in curve
        ),
    )


def figure_importance(importance: dict[str, float], out: Path) -> None:
    """F5: normalised gain importance, horizontal bars sorted descending."""
    ranked = sorted(importance.items(), key=lambda kv: (-kv[1], kv[0]))
    names = [n for n, _ in ranked][::-1]  # barh draws bottom-up: largest on top
    values = [100 * v for _, v in ranked][::-1]
    with rc_context(STYLE):
        fig = Figure(figsize=(6.5, 3.8), layout="constrained")
        ax = fig.subplots()
        ax.barh(names, values, color=VIOLET, edgecolor=SURFACE, linewidth=GAP_PT, height=0.7)
        for y, v in enumerate(values):
            ax.text(v, y, f" {v:.1f} %", va="center", ha="left", color=INK, fontsize=7)
        ax.set_xlim(0, max([*values, 1.0]) * 1.18)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Share of total gain importance (%)")
        ax.set_title("Feature importance of the final model (gain, normalised)", loc="left")
        fig.savefig(out / f"{F5}.png", dpi=DPI)
    write_csv(
        out / f"{F5}.csv",
        ["rank", "feature", "gain_share"],
        ([i, n, v] for i, (n, v) in enumerate(ranked, start=1)),
    )


# --------------------------------------------------------------------------------------------
# Report (numbers read back from the saved files, never typed by hand)


def _pct(text: str) -> str:
    return f"{100 * float(text):.1f}"


def _pm(mean: str, std: str) -> str:
    return f"{_pct(mean)} ± {_pct(std)}"


def write_report(results_dir: Path, figures_dir: Path, models_dir: Path) -> Path:
    dataset = read_csv(results_dir / F_DATASET)
    excluded = read_csv(results_dir / F_EXCLUDED)
    cv_folds = read_csv(results_dir / F_CV_FOLDS)
    summary = {row["metric"]: row for row in read_csv(results_dir / F_CV_SUMMARY)}
    confusion = read_csv(results_dir / F_CONFUSION)
    curve = read_csv(figures_dir / f"{F4}.csv")
    subsets = read_csv(results_dir / F_SUBSETS)
    importance = read_csv(figures_dir / f"{F5}.csv")
    meta = json.loads((models_dir / training.META_FILE).read_text(encoding="utf-8"))

    total_row = next(r for r in dataset if r["subset"] == ALL)
    used = int(total_row["ok_rows"])
    n_excluded = sum(int(r["rows"]) for r in excluded)
    median_frames = float(total_row["median_total_frames"])
    mean_test = statistics.mean(int(r["n_test"]) for r in cv_folds)
    one_video = 100 / mean_test
    # Links relative to report.md's folder, so they work wherever the folders are opened.
    try:
        fig_link = Path(os.path.relpath(figures_dir, results_dir)).as_posix()
    except ValueError:  # Windows: folders on different drives have no relative path
        fig_link = figures_dir.resolve().as_uri()
    closest = min(PAPER_TABLE1, key=lambda row: (abs(row[0] - median_frames), row[0]))
    acc, f1 = summary["accuracy"], summary["f1"]

    lines: list[str] = [
        "# Results: grouped cross-validation of the biometric-anomaly detector",
        "",
        "Generated by `python -m deepfake_detector.train` (plan 003). Every number below is read "
        f"from the CSV files next to this report and in `{fig_link}/`, and from "
        f"`{training.META_FILE}`. Percentages; ± is the sample standard deviation "
        "(ddof = 1) over the 5 outer folds unless stated otherwise.",
        "",
        "## Dataset",
        "",
        f"FaceForensics++ C23, Deepfakes generator. Rows used (status `ok`): **{used}**; "
        f"excluded: **{n_excluded}**.",
        "",
        "| Subset | Rows used | Median decoded frames | Median kept frames |",
        "|---|---:|---:|---:|",
        *(
            f"| {r['subset']} | {r['ok_rows']} | {float(r['median_total_frames']):g} | "
            f"{float(r['median_n_valid']):g} |"
            for r in dataset
        ),
        "",
        "| Excluded status | Rows |",
        "|---|---:|",
        *(f"| `{r['status']}` | {r['rows']} |" for r in excluded),
        "",
        "## Cross-validation",
        "",
        f"`StratifiedGroupKFold({training.N_SPLITS}, shuffle, seed {training.SEED})`; groups are "
        "connected components of the identity graph, so an original, its fake and every video "
        "sharing a face with them are tested together and never trained on. XGBoost uses the "
        f"paper's settings with early stopping ({training.EARLY_STOPPING_ROUNDS} rounds) on a "
        f"grouped ≈ {100 / training.N_SPLITS:.0f} % validation split of each training fold.",
        "",
        "| Metric | Mean ± std |",
        "|---|---:|",
        *(
            f"| {METRIC_LABELS[m]} | {_pm(summary[m]['mean'], summary[m]['std'])} |"
            for m in METRICS
        ),
        "",
        "Per fold (test sizes and class counts):",
        "",
        "| Fold | Train | Test | Test original | Test deepfake | Best iteration | Accuracy | F1 |"
        " ROC AUC |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *(
            f"| {r['fold']} | {r['n_train']} | {r['n_test']} | {r['n_test_original']} | "
            f"{r['n_test_deepfake']} | {r['best_iteration']} | {_pct(r['accuracy'])} | "
            f"{_pct(r['f1'])} | {_pct(r['roc_auc'])} |"
            for r in cv_folds
        ),
        "",
        "Pooled confusion matrix of all out-of-fold predictions (threshold 0.5, deepfake = "
        "positive):",
        "",
        "| True \\ predicted | original | deepfake |",
        "|---|---:|---:|",
        *(f"| {r['true']} | {r['pred_original']} | {r['pred_deepfake']} |" for r in confusion),
        "",
        f"With about {mean_test:.0f} test videos per fold, one video moves a fold's accuracy by "
        f"about {one_video:.1f} points; small differences between numbers here are not "
        "meaningful.",
        "",
        "## Comparison with the paper",
        "",
        "Paper Table 1 rows 16-20 (FaceFusion, trained and evaluated on N frames) and Table 2 "
        "row 9 (all generators).",
        "",
        "| Setting | Frames per video | Accuracy | F1 |",
        "|---|---:|---:|---:|",
        *(
            f"| Paper, Table 1 | {frames} | {100 * a:.1f} | {100 * f:.1f} |"
            for frames, a, f in PAPER_TABLE1
        ),
        f'| Paper, Table 2 "All" | - | {100 * PAPER_TABLE2_ALL[0]:.1f} | '
        f"{100 * PAPER_TABLE2_ALL[1]:.1f} |",
        f"| **This reproduction** (FF++ Deepfakes) | {median_frames:g} (median) | "
        f"**{_pm(acc['mean'], acc['std'])}** | **{_pm(f1['mean'], f1['std'])}** |",
        "",
        f"Our median clip ({median_frames:g} decoded frames) is closest to the paper's "
        f"{closest[0]}-frame row ({100 * closest[1]:.1f} % accuracy, {100 * closest[2]:.1f} % F1). "
        "The paper's generator (FaceFusion) and data differ, so this is a reference point, not a "
        "like-for-like comparison.",
        "",
    ]

    share_low = 100 * float(curve[0]["fraction"])
    share_high = 100 * float(curve[-1]["fraction"])
    shortest = min(PAPER_TABLE1, key=lambda row: row[0])
    longest = max(PAPER_TABLE1, key=lambda row: row[0])
    first, last, before_last = curve[0], curve[-1], curve[-2] if len(curve) > 1 else curve[-1]
    step = 100 * (float(last["accuracy_mean"]) - float(before_last["accuracy_mean"]))
    total = 100 * (float(last["accuracy_mean"]) - float(first["accuracy_mean"]))
    reading = "still rising" if step >= RISING_PP else "falling" if step <= -RISING_PP else "flat"
    lines += [
        "## Learning curve (F4)",
        "",
        f"![F4 learning curve]({fig_link}/{F4}.png)",
        "",
        f"Each outer fold trains on {share_low:.0f}-{share_high:.0f} % of its training groups "
        f"(whole groups, stratified by label; {len(studies.CURVE_SEEDS)} random draws per share "
        "below 100 %, one run at 100 %, which is the full training fold) and is scored on its "
        "full test fold. The draws are averaged within each fold first; ± is the sample std "
        f"(ddof = 1) over the {training.N_SPLITS} per-fold means, so the 100 % row equals the "
        "cross-validation table.",
        "",
        "| Share of training groups | Training videos (mean) | Accuracy | F1 |",
        "|---:|---:|---:|---:|",
        *(
            f"| {100 * float(p['fraction']):.0f} % | {float(p['n_train_mean']):.1f} | "
            f"{_pm(p['accuracy_mean'], p['accuracy_std'])} | {_pm(p['f1_mean'], p['f1_std'])} |"
            for p in curve
        ),
        "",
        f"**Reading: {reading}.** The last step ({100 * float(before_last['fraction']):.0f} → "
        f"{100 * float(last['fraction']):.0f} %) changes mean accuracy by {step:+.1f} points; "
        f"from {100 * float(first['fraction']):.0f} % to {100 * float(last['fraction']):.0f} % "
        f"it changes by {total:+.1f} points. Rule: a last step of at least +{RISING_PP:g} point "
        f"counts as still rising, at most {-RISING_PP:+g} as falling, otherwise flat.",
        "",
        "## Feature combinations (paper Table 3)",
        "",
        f"All {len(subsets)} non-empty subsets of the 9 features, each with the same grouped "
        "5-fold CV. The ranking is descriptive, not a selection step: the final model uses all "
        "9 features, as in the paper. Full list: "
        f"`{F_SUBSETS}` next to this report.",
        "",
    ]
    for title, chosen in (("Top 10", subsets[:10]), ("Bottom 10", subsets[-10:])):
        lines += [
            f"{title}:",
            "",
            "| Rank | Features | Accuracy (mean ± std) | F1 |",
            "|---:|---|---:|---:|",
            *(
                f"| {s['rank']} | {s['features'].replace(';', ', ')} | "
                f"{_pm(s['accuracy_mean'], s['accuracy_std'])} | {_pct(s['f1_mean'])} |"
                for s in chosen
            ),
            "",
        ]
    lines += [
        "## Final model and feature importance (F5)",
        "",
        f"Trained on all {used} rows with {meta['n_estimators']} trees (median best iteration + 1 "
        f"over the folds), XGBoost {meta['xgboost_version']}, saved as `{training.MODEL_FILE}` "
        "with its meta file (feature-spec §5).",
        "",
        f"![F5 feature importance]({fig_link}/{F5}.png)",
        "",
        "| Rank | Feature | Share of gain |",
        "|---:|---|---:|",
        *(f"| {r['rank']} | `{r['feature']}` | {_pct(r['gain_share'])} % |" for r in importance),
        "",
        "## Limitations",
        "",
        "- **One generator, one compression level.** Only FF++ Deepfakes at C23; the model has "
        "never seen other face-swap or lip-sync generators or other compression, and may not "
        "transfer to them.",
        f"- **Short clips.** The median clip has {median_frames:g} frames. The paper reports "
        f"{100 * shortest[1]:.1f} % accuracy at {shortest[0]} frames and {100 * longest[1]:.1f} % "
        f"at {longest[0]} frames (Table 1), so accuracy is expected to be lower on short clips.",
        f"- **Small dataset.** {used} videos; with about {mean_test:.0f} test videos per fold, "
        "differences of a few points are within noise.",
        "- **ADR-001 deviations.** Face detection and head pose come from InsightFace buffalo_l "
        "(SCRFD and its landmark model) instead of Dlib and solvePnP.",
        "- **No occlusion filter.** The paper drops occluded frames (MediaPipe Holistic); this "
        "reproduction does not (feature-spec §2, ADR-001 deviation 2).",
        "- **No tuning.** The paper's XGBoost settings are used as given (user decision "
        "2026-12-01).",
        "",
    ]
    path = results_dir / F_REPORT
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# --------------------------------------------------------------------------------------------
# CLI


def main(
    argv: list[str] | None = None,
    *,
    model_sha256: str = weights.BUFFALO_L_SHA256,
    feature_pool: Sequence[int] | None = None,
) -> int:
    """``model_sha256`` and ``feature_pool`` exist for tests (synthetic tables, a 3-feature
    subset study instead of 511 subsets)."""
    parser = argparse.ArgumentParser(prog="python -m deepfake_detector.train")
    parser.add_argument("--features", type=Path, default=featurize.DEFAULT_OUT)
    parser.add_argument("--models-dir", type=Path, default=training.DEFAULT_MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--quiet", action="store_true", help="print only errors")
    args = parser.parse_args(argv)

    try:
        data = training.load_table(args.features, model_sha256)
        if not args.quiet:
            used = ", ".join(f"{k}: {v}" for k, v in data.n_per_subset().items())
            excluded = ", ".join(f"{k}: {v}" for k, v in data.excluded.items())
            print(f"Rows used: {len(data)} ({used}); excluded: {excluded}")
        results = run_all(data, feature_pool, quiet=args.quiet)
        write_results(results, args.results_dir)
        args.figures_dir.mkdir(parents=True, exist_ok=True)
        figure_learning_curve(results.curve, args.figures_dir)
        figure_importance(results.importance, args.figures_dir)
        training.save_model(results.model, results.meta, args.models_dir)
        report = write_report(args.results_dir, args.figures_dir, args.models_dir)
    except (ValueError, KeyError) as exc:
        # Our own messages (table checks); they name files by base name only.
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        # Only the type: OS error messages may hold paths.
        print(f"error: cannot read or write a file ({type(exc).__name__})", file=sys.stderr)
        return 1
    if not args.quiet:
        print(f"Wrote {report.as_posix()}, figures {F4}, {F5}, model {training.MODEL_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
