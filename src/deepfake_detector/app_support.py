"""Non-UI helpers of the app (plan 004): the temporary upload, model loading, the training
reference and the charts. No Streamlit calls here, so everything is testable without a server.

Nothing in this module logs or raises with a file name, a path of a user video, frames or
embeddings (Non-negotiable rule 5).
"""

from __future__ import annotations

import shutil
import tempfile
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import IO, Any

import altair as alt
import numpy as np
import pandas as pd
import xgboost as xgb
from numpy.typing import NDArray

from . import featurize, training
from .app_charts import chart_theme
from .features import FEATURE_NAMES, STATUS_OK
from .figures import FAKE, INK, REAL, SIM_BIN, SIM_EDGES, SIM_HIGH, SIM_LOW, VIOLET
from .training import sha256_file

VIDEO_TYPES = ("mp4", "mov", "avi", "mkv")
MAX_UPLOAD_MB = 200
DEFAULT_TABLE = featurize.DEFAULT_OUT
TEMP_PREFIX = "deepfake-check-"
CLEANUP_RETRIES = 1
CLEANUP_WAIT_S = 0.5

# Model loading outcomes, each mapped to one § Copy error in app.py.
MODEL_OK = "ok"
MODEL_MISSING = "missing"
MODEL_REFUSED = "refused"


def app_version() -> str:
    return metadata.version("deepfake-detector")


# --------------------------------------------------------------------------------------------
# Temporary upload


def upload_suffix(name: str) -> str:
    """File extension to give the temporary copy: one of VIDEO_TYPES, otherwise none."""
    ext = Path(name).suffix.lower().lstrip(".")
    return f".{ext}" if ext in VIDEO_TYPES else ""


@dataclass
class TempVideo:
    """The temporary copy of one upload. ``removed`` is set when its block ends: False means the
    folder could not be deleted (shown with the P4 notice; the next app start removes it)."""

    path: Path
    removed: bool = False


def remove_folder(folder: Path) -> bool:
    """Delete ``folder`` and its contents; retry once after a short wait (Windows may still hold
    a just-written file, e.g. during an antivirus scan). Never raises; True when it is gone."""
    for attempt in range(1 + CLEANUP_RETRIES):
        try:
            shutil.rmtree(folder)
        except FileNotFoundError:
            return True
        except OSError:
            if attempt < CLEANUP_RETRIES:
                time.sleep(CLEANUP_WAIT_S)
            continue
        return True
    return not folder.exists()


@contextmanager
def temporary_video(data: IO[bytes], suffix: str) -> Iterator[TempVideo]:
    """Copy the upload into a fresh temporary folder and yield it as :class:`TempVideo`.

    The folder is deleted when the block ends: after success, after an exception, and after
    Streamlit's stop/rerun exceptions. Deleting never raises, so it can neither hide the block's
    own exception nor turn a finished analysis into an error; check ``removed`` afterwards. The
    file is named ``video<suffix>``, never after the user's file. Callers must close the decoder
    inside the block (``Video`` is a context manager) so Windows can delete the file.
    """
    folder = Path(tempfile.mkdtemp(prefix=TEMP_PREFIX))
    temp = TempVideo(folder / f"video{suffix}")
    try:
        with temp.path.open("wb") as out:
            shutil.copyfileobj(data, out)
        yield temp
    finally:
        temp.removed = remove_folder(folder)


def remove_stale_temp(root: Path | None = None) -> int:
    """Delete ``deepfake-check-*`` folders left in the temp dir by an earlier run (a crash, a
    killed server or a failed cleanup). Run once at app start; returns how many were removed."""
    base = Path(tempfile.gettempdir()) if root is None else root
    return sum(remove_folder(p) for p in base.glob(f"{TEMP_PREFIX}*") if p.is_dir())


# --------------------------------------------------------------------------------------------
# Upload held by Streamlit


@contextmanager
def released_upload(manager: Any, session_id: str, file_id: str) -> Iterator[None]:
    """Remove the upload from Streamlit's server-side storage when the block ends, also after
    an error or Stop (review r1 finding 1). A new uploader key alone does not free it: in
    Streamlit 1.67 ``MemoryUploadedFileManager`` drops a file only on ``remove_file`` (the
    uploader's delete button) or at session end.

    ``remove_file`` is internal API of the runtime class, checked on Streamlit 1.67.0, and is
    not declared by the public ``UploadedFileManager`` protocol. If a manager lacks it, all of
    this session's files are removed with the protocol's ``remove_session_files`` instead (the
    app has one uploader), so the release never silently does nothing. Removing an unknown id
    is a no-op, so calling this twice is safe.
    """
    try:
        yield
    finally:
        remove = getattr(manager, "remove_file", None)
        if callable(remove):
            remove(session_id, file_id)
        else:
            manager.remove_session_files(session_id)


# --------------------------------------------------------------------------------------------
# Models


@dataclass(frozen=True)
class Detector:
    status: str  # MODEL_OK, MODEL_MISSING or MODEL_REFUSED
    booster: xgb.Booster | None = None
    meta: Mapping[str, Any] | None = None


def load_detector(models_dir: Path = training.DEFAULT_MODELS_DIR) -> Detector:
    """Load the plan 003 model with ``training.load_model`` (its refusal checks unchanged)."""
    if (
        not (models_dir / training.MODEL_FILE).is_file()
        or not (models_dir / training.META_FILE).is_file()
    ):
        return Detector(MODEL_MISSING)
    try:
        booster, meta = training.load_model(models_dir)
    except (training.ModelMismatchError, xgb.core.XGBoostError, OSError):
        return Detector(MODEL_REFUSED)
    return Detector(MODEL_OK, booster, meta)


def predict(booster: xgb.Booster, values: NDArray[np.float64]) -> float:
    """P(deepfake) for one video's 9 features."""
    return float(training.predict_booster(booster, values.reshape(1, -1))[0])


def uses_gpu(providers: Mapping[str, str]) -> bool:
    """True when every face-model session runs on CUDA (otherwise the CPU notice is shown)."""
    from .faces import CUDA

    return bool(providers) and all(p == CUDA for p in providers.values())


# --------------------------------------------------------------------------------------------
# Training reference (feature chart)

SUBSET_LABEL = {"original": "real", "Deepfakes": "deepfake"}
THIS_VIDEO = "this video"


def load_reference(path: Path, meta: Mapping[str, Any]) -> pd.DataFrame | None:
    """Training ``ok`` rows as long data (subset, feature, value), or None when the table is
    missing, unreadable or not the one the model was trained on (SHA-256 from the meta file).
    No video IDs are kept."""
    if not path.is_file():
        return None
    try:
        if sha256_file(path) != meta.get("feature_table_sha256"):
            return None
        rows = featurize.read_table(path)
    except (OSError, ValueError):
        return None
    records = [
        (SUBSET_LABEL[r.video.subset], name, float(v))
        for r in rows
        if r.status == STATUS_OK and r.values is not None
        for name, v in zip(FEATURE_NAMES, r.values, strict=True)
    ]
    if not records:
        return None
    return pd.DataFrame.from_records(records, columns=["subset", "feature", "value"])


def feature_table(values: NDArray[np.float64], reference: pd.DataFrame | None) -> pd.DataFrame:
    """Table view of the feature chart: this video and the training medians per subset."""
    table = pd.DataFrame({"feature": list(FEATURE_NAMES), THIS_VIDEO: values.astype(float)})
    if reference is not None:
        medians = reference.groupby(["feature", "subset"])["value"].median().unstack("subset")
        for subset in ("real", "deepfake"):
            table[f"training median ({subset})"] = [
                float(medians.loc[name, subset]) for name in FEATURE_NAMES
            ]
    return table


# --------------------------------------------------------------------------------------------
# Charts (plan 004 § Charts)


def histogram_frame(below: int, counts: NDArray[np.int64]) -> pd.DataFrame:
    """One row per F1 bin: bin edges and share of all pairs in percent (pairs below SIM_LOW
    count in the total, so the bars sum to less than 100 % when there are any)."""
    total = below + int(counts.sum())
    share = 100 * counts / total if total else np.zeros(len(counts))
    return pd.DataFrame({"lo": SIM_EDGES[:-1], "hi": SIM_EDGES[1:], "share": share})


def histogram_chart(below: int, counts: NDArray[np.int64]) -> alt.Chart:
    data = histogram_frame(below, counts)
    chart: alt.Chart = (
        alt.Chart(data)
        .mark_bar(color=VIOLET, binSpacing=2)
        .encode(
            x=alt.X(
                "lo:Q",
                bin=alt.Bin(binned=True, step=SIM_BIN),
                scale=alt.Scale(domain=[SIM_LOW, SIM_HIGH]),
                title="Similarity between two frames",
            ),
            x2="hi:Q",
            y=alt.Y("share:Q", title="Share of frame pairs (%)"),
            tooltip=[
                alt.Tooltip("lo:Q", title="from", format=".2f"),
                alt.Tooltip("hi:Q", title="to", format=".2f"),
                alt.Tooltip("share:Q", title="share (%)", format=".2f"),
            ],
        )
        .properties(height=260)
    )
    return chart_theme(chart)


def histogram_table(below: int, counts: NDArray[np.int64]) -> pd.DataFrame:
    """Table view of the histogram (plan 005 criterion 7): pair count and share per bin, with
    the same column titles as the chart's tooltip."""
    data = histogram_frame(below, counts)
    return pd.DataFrame(
        {
            "from": data["lo"],
            "to": data["hi"],
            "frame pairs": counts.astype(int),
            "share (%)": data["share"].round(2),
        }
    )


def _jitter(n: int, seed: int) -> NDArray[np.float64]:
    return np.random.default_rng(seed).uniform(-0.3, 0.3, size=n)


def feature_chart_frame(values: NDArray[np.float64], reference: pd.DataFrame) -> pd.DataFrame:
    """Long data for the 3 x 3 feature chart: training dots (jittered, fixed seed) and this
    video's 9 values."""
    dots = reference.assign(group=reference["subset"], kind="training")
    dots = dots.assign(x=dots["subset"].map({"real": 0.0, "deepfake": 1.0}))
    dots["x"] = dots["x"] + _jitter(len(dots), seed=0)
    video = pd.DataFrame(
        {
            "subset": THIS_VIDEO,
            "feature": list(FEATURE_NAMES),
            "value": values.astype(float),
            "group": THIS_VIDEO,
            "kind": THIS_VIDEO,
            "x": 2.0,
        }
    )
    return pd.concat([dots, video], ignore_index=True)


LEGEND = alt.Legend(title=None, orient="top", symbolOpacity=1)
"""One legend for colour and shape (identical settings make Vega-Lite merge them); opaque
symbols, since the training dots themselves are drawn at low opacity."""


def feature_chart(values: NDArray[np.float64], reference: pd.DataFrame) -> alt.FacetChart:
    data = feature_chart_frame(values, reference)
    colour = alt.Color(
        "group:N",
        scale=alt.Scale(domain=["real", "deepfake", THIS_VIDEO], range=[REAL, FAKE, INK]),
        legend=LEGEND,
    )
    shape = alt.Shape(
        "group:N",
        scale=alt.Scale(
            domain=["real", "deepfake", THIS_VIDEO], range=["circle", "circle", "diamond"]
        ),
        # Same title and orient as the colour legend, so Vega-Lite merges the two and the
        # legend shows "this video" as the black diamond (plan 004 QA finding 2).
        legend=LEGEND,
    )
    x = alt.X("x:Q", axis=None, scale=alt.Scale(domain=[-0.5, 2.5]))
    y = alt.Y("value:Q", title=None, scale=alt.Scale(zero=False))
    base = alt.Chart().encode(x=x, y=y, color=colour, shape=shape)
    dots = (
        base.transform_filter(alt.datum.kind == "training")
        .mark_point(filled=True, size=40, opacity=0.35, stroke="white", strokeWidth=2)
        .encode(tooltip=[alt.Tooltip("subset:N"), alt.Tooltip("value:Q", format=".4g")])
    )
    diamond = (
        base.transform_filter(alt.datum.kind == THIS_VIDEO)
        .mark_point(filled=True, size=160, opacity=1.0)
        .encode(tooltip=[alt.Tooltip("feature:N"), alt.Tooltip("value:Q", format=".4g")])
    )
    label = (
        alt.Chart()
        .transform_filter((alt.datum.kind == THIS_VIDEO) & (alt.datum.feature == FEATURE_NAMES[0]))
        .mark_text(align="center", dy=-14, color=INK)
        .encode(x=x, y=y, text=alt.value(THIS_VIDEO))
    )
    chart: alt.FacetChart = (
        alt.layer(dots, diamond, label, data=data)
        .properties(width=180, height=140)
        .facet(
            facet=alt.Facet("feature:N", sort=list(FEATURE_NAMES), title=None),
            columns=3,
        )
        .resolve_scale(y="independent")
    )
    return chart_theme(chart)
