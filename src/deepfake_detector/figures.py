"""Report figures F1-F3 from the feature table and the embedding cache (plan 002, R7).

Usage::

    uv run python -m deepfake_detector.figures [--pairs 006,025]

Writes PNGs (200 dpi) to ``reports/figures/`` (gitignored), each with a ``.csv`` of the plotted
values next to it. Figures show aggregate statistics only: no faces, no file paths.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import rc_context
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.typing import RcKeyType
from numpy.typing import NDArray

from . import cache, features, featurize
from .featurize import FeatureRow
from .filters import MIN_VALID_FRAMES

DEFAULT_OUT = Path("reports/figures")
MAIN_ERRORS: tuple[type[Exception], ...] = (*cache.READ_ERRORS, features.NonUnitEmbeddingError)
DPI = 200

# Colours validated in plan 002 AC 7 (dataviz validator, light mode, all checks PASS).
REAL = "#2a78d6"
FAKE = "#eb6834"
INK = "#1f2328"  # titles, labels, values: neutral ink, never a series colour
INK_MUTED = "#59636e"
GRID = "#e3e6ea"
SURFACE = "#ffffff"
# One series colour for single-series charts (F4-F5, the app histogram), validated with the
# dataviz validator (plan 003 AC 9). Blue/orange stay reserved for real/Deepfakes (plan 002).
VIOLET = "#6250d6"
GAP_PT = 2 * 72 / DPI  # a 2 px surface-coloured gap between touching marks, in points
SUBSET_STYLE = {"original": ("Real", REAL), "Deepfakes": ("Deepfakes", FAKE)}

STYLE: dict[RcKeyType, Any] = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "xtick.labelcolor": INK_MUTED,
    "ytick.labelcolor": INK_MUTED,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "text.color": INK,
    "font.size": 8,
    "legend.frameon": False,
    "legend.fontsize": 8,
}

# F1: pairwise similarity histograms.
SIM_LOW, SIM_HIGH, SIM_BIN = 0.4, 1.0, 0.01
SIM_EDGES = np.round(np.linspace(SIM_LOW, SIM_HIGH, round((SIM_HIGH - SIM_LOW) / SIM_BIN) + 1), 2)

# F2: y-axis label (with unit) per feature.
FEATURE_UNITS = {
    "mean": "mean similarity",
    "variance": "variance (similarity²)",
    "skewness": "skewness (unitless)",
    "kurtosis": "excess kurtosis (unitless)",
    "p25": "25th percentile (similarity)",
    "p50": "median (similarity)",
    "p75": "75th percentile (similarity)",
    "var_mean_ratio": "variance / mean (similarity)",
    "kurt_var_ratio": "kurtosis / variance (1/similarity²)",
}

# F3: data quality.
PAPER_BEST_FRAMES = 2000
FRAMES_BIN = 50


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow(
                "" if v is None else repr(v) if isinstance(v, float) else v for v in row
            )


def _legend(fig: Figure, extra: Sequence[Artist] = ()) -> None:
    """Figure legend below the panels, clear of the title and the data."""
    handles: list[Artist] = [Patch(facecolor=c, label=name) for name, c in SUBSET_STYLE.values()]
    handles.extend(extra)
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))


def _pairs(rows: Sequence[FeatureRow]) -> dict[str, dict[str, FeatureRow]]:
    by_pair: dict[str, dict[str, FeatureRow]] = {}
    for row in rows:
        by_pair.setdefault(row.video.pair_id, {})[row.video.subset] = row
    return by_pair


def _pair_ok(pair: dict[str, FeatureRow]) -> bool:
    return all(
        s in pair and pair[s].status == features.STATUS_OK for s in ("original", "Deepfakes")
    )


def _variance(row: FeatureRow) -> float:
    if row.values is None:
        raise ValueError(f"{row.video.name}: no features")
    return float(row.values[features.FEATURE_NAMES.index("variance")])


def select_pairs(rows: Sequence[FeatureRow], requested: Sequence[str] | None) -> list[str]:
    """Two pair IDs for F1: ``requested``, or the two ``ok`` pairs whose fake-minus-real
    variance difference is largest."""
    by_pair = _pairs(rows)
    if requested is not None:
        if len(requested) != 2:
            raise ValueError("--pairs needs exactly two pair IDs, e.g. 006,025")
        if requested[0] == requested[1]:
            raise ValueError(f"--pairs names pair {requested[0]} twice; give two different pairs")
        for pair_id in requested:
            if pair_id not in by_pair:
                raise ValueError(f"pair {pair_id} is not in the feature table")
            if not _pair_ok(by_pair[pair_id]):
                statuses = ", ".join(
                    f"{r.video.name}: {r.status}" for r in by_pair[pair_id].values()
                )
                raise ValueError(f"pair {pair_id} has no features for both videos ({statuses})")
        return list(requested)
    ok = [p for p, pair in by_pair.items() if _pair_ok(pair)]
    if len(ok) < 2:
        raise ValueError("fewer than two pairs with status ok for both videos")
    diff = {p: _variance(by_pair[p]["Deepfakes"]) - _variance(by_pair[p]["original"]) for p in ok}
    return sorted(ok, key=lambda p: (-diff[p], p))[:2]


def similarity_shares(s: NDArray[np.float64]) -> tuple[int, NDArray[np.int64]]:
    """(count below SIM_LOW, counts per SIM_EDGES bin). Values just above 1.0 from float
    rounding go into the last bin; nothing is dropped."""
    below = int(np.count_nonzero(s < SIM_LOW))
    counts, _ = np.histogram(np.clip(s[s >= SIM_LOW], None, SIM_HIGH), bins=SIM_EDGES)
    return below, counts.astype(np.int64)


def figure_similarity(
    rows: Sequence[FeatureRow], pair_ids: Sequence[str], cache_dir: Path, out: Path
) -> None:
    """F1: 2 x 2 histograms, real videos on top, their fakes below (paper Figure 2 style)."""
    by_pair = _pairs(rows)
    table: list[list[object]] = []
    with rc_context(STYLE):
        fig = Figure(figsize=(8, 5.6), layout="constrained")
        axes = fig.subplots(2, 2, sharex=True, sharey=True)
        for col, pair_id in enumerate(pair_ids):
            for r, subset in enumerate(("original", "Deepfakes")):
                row = by_pair[pair_id][subset]
                record = cache.read(cache.cache_path(cache_dir, subset, row.video.video_id))
                # feature-spec §4: the cache must be the one the feature table was built from,
                # or F1 would mix new similarities with old pair selection and F2 values.
                if (record.spec_version, record.model_sha256) != (
                    row.spec_version,
                    row.model_sha256,
                ):
                    raise ValueError(
                        f"{row.video.name}: cache changed since the feature table was written; "
                        "run featurize again"
                    )
                s = features.pairwise_similarities(record.embeddings)
                below, counts = similarity_shares(s)
                shares = 100.0 * counts / s.size
                ax: Axes = axes[r][col]
                name, colour = SUBSET_STYLE[subset]
                ax.bar(
                    SIM_EDGES[:-1],
                    shares,
                    width=SIM_BIN,
                    align="edge",
                    color=colour,
                    edgecolor=SURFACE,
                    linewidth=GAP_PT,
                )
                ax.set_xlim(SIM_LOW, SIM_HIGH)
                identity = (
                    f"target {row.video.pair_id}, source {row.video.identities.split(';')[1]}"
                    if subset == "Deepfakes"
                    else f"identity {row.video.pair_id}"
                )
                ax.set_title(f"{name} {row.video.video_id} ({identity})", loc="left")
                ax.text(
                    0.02,
                    0.96,
                    f"{record.kept:,} frames, {s.size:,} pairs\n"
                    f"< {SIM_LOW}: {below:,} pairs ({100.0 * below / s.size:.1f}%)",
                    transform=ax.transAxes,
                    va="top",
                    color=INK_MUTED,
                    fontsize=7,
                )
                table.append(
                    [
                        pair_id,
                        row.video.video_id,
                        subset,
                        None,
                        SIM_LOW,
                        below,
                        100.0 * below / s.size,
                    ]
                )
                table.extend(
                    [pair_id, row.video.video_id, subset, float(lo), float(hi), int(c), float(p)]
                    for lo, hi, c, p in zip(
                        SIM_EDGES[:-1], SIM_EDGES[1:], counts, shares, strict=True
                    )
                )
        for ax in axes[1]:
            ax.set_xlabel("Similarity of two frames' ArcFace embeddings (dot product)")
        for ax in axes[:, 0]:
            ax.set_ylabel("Share of frame pairs (%)")
        fig.suptitle(
            "Pairwise identity similarity within one video: real (top) vs. its Deepfakes (bottom)",
            x=0.01,
            ha="left",
            fontsize=10,
        )
        _legend(fig)
        fig.savefig(out / "f1_similarity_histograms.png", dpi=DPI)
    _write_csv(
        out / "f1_similarity_histograms.csv",
        ["pair_id", "video_id", "subset", "bin_left", "bin_right", "count", "share_pct"],
        table,
    )


def figure_features(rows: Sequence[FeatureRow], out: Path) -> None:
    """F2: 3 x 3 small multiples, one per feature, per-video values real vs. Deepfakes."""
    ok = [r for r in rows if r.status == features.STATUS_OK and r.values is not None]
    rng = np.random.default_rng(0)  # fixed jitter: same figure on every run
    jitter = {id(r): float(rng.uniform(-0.18, 0.18)) for r in ok}
    counts = {s: sum(r.video.subset == s for r in ok) for s in SUBSET_STYLE}
    with rc_context(STYLE):
        fig = Figure(figsize=(9, 8.5), layout="constrained")
        axes = fig.subplots(3, 3)
        for i, name in enumerate(features.FEATURE_NAMES):
            ax: Axes = axes.flat[i]
            for x, (subset, (_label, colour)) in enumerate(SUBSET_STYLE.items()):
                group = [r for r in ok if r.video.subset == subset]
                ys = np.array([r.values[i] for r in group if r.values is not None])
                ax.scatter(
                    [x + jitter[id(r)] for r in group],
                    ys,
                    s=10,
                    color=colour,
                    edgecolors=SURFACE,
                    linewidths=GAP_PT / 2,
                    alpha=0.85,
                    zorder=2,
                )
                if ys.size:
                    median = float(np.median(ys))
                    ax.hlines(median, x - 0.3, x + 0.3, color=INK, linewidth=GAP_PT, zorder=3)
            ax.set_xticks(
                [0, 1], [f"{label}\n(n={counts[s]})" for s, (label, _) in SUBSET_STYLE.items()]
            )
            ax.set_xlim(-0.5, 1.5)
            ax.grid(axis="x", visible=False)
            ax.set_title(name, loc="left")
            ax.set_ylabel(FEATURE_UNITS[name])
        fig.suptitle(
            "The 9 similarity-distribution features per video: real vs. Deepfakes "
            "(one dot per video, line = median)",
            x=0.01,
            ha="left",
            fontsize=10,
        )
        _legend(fig, [Line2D([], [], color=INK, linewidth=GAP_PT, label="median per group")])
        fig.savefig(out / "f2_feature_comparison.png", dpi=DPI)
    _write_csv(
        out / "f2_feature_comparison.csv",
        ["video_id", "subset", "pair_id", "feature", "value"],
        (
            [r.video.video_id, r.video.subset, r.video.pair_id, name, float(r.values[i])]
            for r in ok
            if r.values is not None
            for i, name in enumerate(features.FEATURE_NAMES)
        ),
    )


def figure_quality(rows: Sequence[FeatureRow], out: Path) -> None:
    """F3: histogram of kept frames per video, one panel per subset, with reference lines."""
    cached = [r for r in rows if r.n_valid is not None]
    top = max([PAPER_BEST_FRAMES, *(r.n_valid or 0 for r in cached)])
    edges = np.arange(0, top + 2 * FRAMES_BIN, FRAMES_BIN)
    table: list[list[object]] = []
    tallest = 0
    with rc_context(STYLE):
        fig = Figure(figsize=(8, 5), layout="constrained")
        axes = fig.subplots(2, 1, sharex=True, sharey=True)
        for ax, (subset, (label, colour)) in zip(axes, SUBSET_STYLE.items(), strict=True):
            values = [
                r.n_valid for r in cached if r.video.subset == subset and r.n_valid is not None
            ]
            counts, _ = np.histogram(values, bins=edges)
            tallest = max(tallest, int(counts.max(initial=0)))
            ax.bar(
                edges[:-1],
                counts,
                width=FRAMES_BIN,
                align="edge",
                color=colour,
                edgecolor=SURFACE,
                linewidth=GAP_PT,
            )
            ax.set_title(f"{label} ({len(values)} videos with a cache)", loc="left")
            ax.set_ylabel("Videos (count)")
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            for x, text, align in (
                (MIN_VALID_FRAMES, f" minimum {MIN_VALID_FRAMES} frames", "left"),
                (
                    PAPER_BEST_FRAMES,
                    f"paper's best accuracy ≥ {PAPER_BEST_FRAMES} frames ",
                    "right",
                ),
            ):
                ax.axvline(x, color=INK_MUTED, linewidth=GAP_PT, zorder=3)
                ax.text(
                    x,
                    0.95,
                    text,
                    ha=align,
                    transform=ax.get_xaxis_transform(),
                    va="top",
                    color=INK_MUTED,
                    fontsize=7,
                )
            table.extend(
                [subset, int(lo), int(hi), int(c)]
                for lo, hi, c in zip(edges[:-1], edges[1:], counts, strict=True)
            )
        # Headroom above the tallest bar keeps the reference labels clear of the data.
        axes[0].set_ylim(0, tallest * 1.3 + 1)
        axes[1].set_xlabel("Kept frames per video (n_valid, frames)")
        fig.suptitle(
            "Data quality: kept frames per video after the face and pose filters",
            x=0.01,
            ha="left",
            fontsize=10,
        )
        _legend(fig)
        fig.savefig(out / "f3_data_quality.png", dpi=DPI)
    _write_csv(out / "f3_data_quality.csv", ["subset", "bin_left", "bin_right", "count"], table)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m deepfake_detector.figures")
    parser.add_argument("--features", type=Path, default=featurize.DEFAULT_OUT)
    parser.add_argument("--cache-dir", type=Path, default=featurize.DEFAULT_CACHE_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pairs", help="two pair IDs for F1, e.g. 006,025")
    args = parser.parse_args(argv)

    try:
        rows = featurize.read_table(args.features)
        requested = [p.strip() for p in args.pairs.split(",")] if args.pairs else None
        pair_ids = select_pairs(rows, requested)
        args.out.mkdir(parents=True, exist_ok=True)
        figure_similarity(rows, pair_ids, args.cache_dir, args.out)
        figure_features(rows, args.out)
        figure_quality(rows, args.out)
    except MAIN_ERRORS as exc:
        # ValueError messages here are ours (pair IDs, column checks); OS errors may hold
        # paths, so only their type is shown.
        detail = str(exc) if type(exc) is ValueError else type(exc).__name__
        print(f"error: {detail}", file=sys.stderr)
        return 1
    print(f"F1 pairs: {', '.join(pair_ids)}")
    print(
        "Wrote f1_similarity_histograms, f2_feature_comparison, f3_data_quality "
        f"(.png, .csv) to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
