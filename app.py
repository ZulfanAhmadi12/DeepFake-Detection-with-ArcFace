"""Deepfake check: the local Streamlit app (plan 004, R9-R12).

Run with ``uv run streamlit run app.py``. UI only: analysis, wording and charts live in
``deepfake_detector.analyze``, ``result``, ``app_support`` and ``app_text``.

Privacy (Non-negotiable rules 1, 5): the upload is copied into a temporary directory that is
removed when the analysis ends (success, error or Stop), the uploader is reset afterwards so
Streamlit drops its copy, and session state keeps only numbers (no frames, embeddings or
similarities). Errors are shown with fixed texts; no file name or path reaches the page or logs.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from deepfake_detector import analyze, result, weights
from deepfake_detector import app_charts as charts
from deepfake_detector import app_support as support
from deepfake_detector import app_text as text
from deepfake_detector.analyze import AnalysisResult
from deepfake_detector.faces import FaceModel
from deepfake_detector.features import STATUS_NOT_ENOUGH_FRAMES, STATUS_OK
from deepfake_detector.video import VideoError

RESULT_FILE = "deepfake-analysis.json"


class NotReadyError(RuntimeError):
    """Detector model missing or refused; raised inside the cached loader so that a failure is
    not cached and a page reload after fixing it works."""


@st.cache_resource(show_spinner=False)
def load_detector() -> support.Detector:
    detector = support.load_detector()
    if detector.status != support.MODEL_OK:
        raise NotReadyError(detector.status)
    return detector


@st.cache_resource(show_spinner=False)
def remove_stale_temp() -> None:
    """Once per server start: delete temp folders an earlier run could not (P4 notice)."""
    support.remove_stale_temp()


@st.cache_resource(show_spinner=False)
def load_face_model() -> FaceModel:
    return FaceModel(weights.DEFAULT_MODELS_DIR)  # WeightsError is not cached either


def error(message: str) -> dict[str, Any]:
    return {"error": message}


def run_analysis(upload: Any) -> dict[str, Any]:
    """Analyse one upload; returns the outcome kept in session state (numbers or an error)."""
    try:
        detector = load_detector()
    except NotReadyError as exc:
        missing = str(exc) == support.MODEL_MISSING
        return error(text.ERROR_MODEL_MISSING if missing else text.ERROR_MODEL_REFUSED)
    try:
        model = load_face_model()
    except weights.WeightsError:
        return error(text.ERROR_WEIGHTS_MISSING)
    except Exception:
        # onnxruntime / CUDA / InsightFace start-up failure (review r1 finding 3, P4 text).
        return error(text.ERROR_FACE_MODEL)
    cpu = not support.uses_gpu(model.providers)
    if cpu:
        st.info(text.NOTICE_CPU, icon=":material/memory:")
    bar = st.progress(0.0, text=text.STEP_READING)

    def on_progress(step: str, n: int, m: int) -> None:
        if step == analyze.STEP_FACES:
            bar.progress(min(n / m, 1.0), text=text.STEP_FACES.format(n=f"{n:,}", m=f"{m:,}"))
        elif step == analyze.STEP_COMPARING:
            bar.progress(1.0, text=text.STEP_COMPARING)
        else:
            bar.progress(0.0, text=text.STEP_READING)

    upload.seek(0)
    analysis: AnalysisResult | None = None
    failure: str | None = None
    with support.temporary_video(upload, support.upload_suffix(upload.name)) as temp:
        # Only the analysis is inside this try; deleting the temp folder happens when the
        # `with` ends and never raises (review r1 finding 2). Stop/rerun are BaseException.
        try:
            analysis = analyze.analyze_video(temp.path, model.analyse, on_progress=on_progress)
        except analyze.TooLongError:
            failure = text.ERROR_TOO_LONG
        except VideoError:
            failure = text.ERROR_UNREADABLE
        except Exception:
            # A decoder or face-model failure on the video's frames: shown as unreadable, with
            # no details (they could hold a path).
            failure = text.ERROR_UNREADABLE
    bar.empty()
    outcome = scored(analysis, failure, detector, cpu)
    outcome["temp_left"] = not temp.removed
    return outcome


def scored(
    analysis: AnalysisResult | None, failure: str | None, detector: support.Detector, cpu: bool
) -> dict[str, Any]:
    """Turn an analysis (or its failure text) into the outcome: an error or the scored result."""
    if failure is not None or analysis is None:
        return error(failure or text.ERROR_UNREADABLE)
    if analysis.status == STATUS_NOT_ENOUGH_FRAMES:
        return error(text.ERROR_TOO_FEW.format(kept=f"{analysis.kept:,}"))
    if analysis.status != STATUS_OK or analysis.values is None:
        return error(text.ERROR_DEGENERATE)
    if detector.booster is None:
        return error(text.ERROR_MODEL_REFUSED)
    bar = st.progress(1.0, text=text.STEP_SCORING)
    p = support.predict(detector.booster, analysis.values)
    bar.empty()
    return {"analysis": analysis, "p": p, "cpu": cpu}


def show_outcome(outcome: dict[str, Any]) -> None:
    """Design guide § 5 sections 4-6: the result block, the notes and the explanation. An error
    takes the result's place, and then no scale, notes or tabs are shown (criterion 9)."""
    with st.container(border=True):
        st.header(text.RESULT_HEADING)
        if "error" in outcome:
            st.error(outcome["error"], icon=":material/error:")
            if outcome.get("temp_left"):
                st.warning(text.NOTICE_TEMP_LEFT, icon=":material/delete:")
            return
        analysis: AnalysisResult = outcome["analysis"]
        p: float = outcome["p"]
        meta = load_detector().meta or {}
        show_result(analysis, p, meta)
    show_notes(analysis, meta, outcome["cpu"], bool(outcome.get("temp_left")))
    show_why(analysis, meta)


def show_result(analysis: AnalysisResult, p: float, meta: Mapping[str, Any]) -> None:
    """Headline, lean and the "estimate, not a verdict" line in text ink (no success/error
    colours), the probability scale, then the download (criterion 4)."""
    st.subheader(result.headline(p))
    st.markdown(f"**{result.LEAN_TEXT[result.lean(p)]}**")
    st.markdown(text.UNDER_LEAN)
    st.altair_chart(charts.probability_scale(p), width="stretch", alt=charts.scale_alt(p))
    payload = result.download_payload(analysis, p, meta, support.app_version())
    st.download_button(
        text.DOWNLOAD_BUTTON,
        data=json.dumps(payload, indent=2),
        file_name=RESULT_FILE,
        mime="application/json",
        help=text.DOWNLOAD_HELP,
        on_click="ignore",
        icon=":material/download:",
    )


def show_notes(
    analysis: AnalysisResult, meta: Mapping[str, Any], cpu: bool, temp_left: bool
) -> None:
    """Frames line first, then the notes that need attention, then the always-shown notes as
    plain text (criterion 5)."""
    st.header(text.NOTES_HEADING)
    st.markdown(result.frames_line(analysis))
    notes = result.caveats(analysis, meta)
    if notes.short_video:
        st.warning(notes.short_video, icon=":material/timer:")
    if notes.dropped:
        st.warning(notes.dropped, icon=":material/warning:")
    if temp_left:
        st.warning(text.NOTICE_TEMP_LEFT, icon=":material/delete:")
    st.markdown(notes.training)
    st.markdown(notes.largest_face)
    if cpu:
        st.markdown(text.NOTICE_CPU)


def show_why(analysis: AnalysisResult, meta: Mapping[str, Any]) -> None:
    """The charts and the table behind tabs, histogram first (criterion 6)."""
    st.header(text.WHY_HEADING)
    similarity, measurements, table = st.tabs(
        [text.TAB_SIMILARITY, text.TAB_MEASUREMENTS, text.TAB_TABLE]
    )
    with similarity:
        st.altair_chart(
            support.histogram_chart(analysis.below_hist, analysis.hist_counts),
            alt="Histogram of pairwise face similarity for this video",
        )
        st.caption(text.HISTOGRAM_CAPTION)
        if analysis.below_hist:
            st.caption(text.HISTOGRAM_BELOW_NOTE.format(n=f"{analysis.below_hist:,}"))
        with st.expander(text.HISTOGRAM_TABLE_EXPANDER):
            st.dataframe(
                support.histogram_table(analysis.below_hist, analysis.hist_counts),
                hide_index=True,
                alt="Histogram of pairwise face similarity for this video, as a table",
            )
    values = analysis.values
    if values is None:
        return
    reference = support.load_reference(support.DEFAULT_TABLE, meta)
    with measurements:
        if reference is None:
            st.caption(text.REFERENCE_HIDDEN)
        else:
            st.altair_chart(
                support.feature_chart(values, reference),
                width="content",
                alt="This video's 9 measurements next to the training videos",
            )
            st.caption(text.FEATURE_CHART_CAPTION)
    with table:
        st.dataframe(
            support.feature_table(values, reference),
            hide_index=True,
            alt="This video's 9 measurements and the training medians",
        )


def show_about() -> None:
    """Design guide § 5 section 7: collapsed, numbers from the model meta (criterion 8). Not
    shown while the detector model is missing (the analysis then explains how to set it up)."""
    try:
        meta = load_detector().meta
    except NotReadyError:
        return
    if meta:
        with st.expander(text.ABOUT_TITLE):
            st.markdown(result.about_text(meta))


def upload_and_analyse() -> None:
    """The uploader and the Analyse button.

    The upload (a BytesIO copy of the video) is a local here, never a module global:
    Streamlit keeps old script runs' globals reachable (through ``st.cache_resource``
    functions and widget metadata), so a global copy would outlive the analysis. It is also
    closed in ``finally``, which frees its buffer in every run (plan 004 QA finding 1).
    """
    with st.container(border=True):  # design guide § 5 section 2
        st.header(text.UPLOAD_HEADING)
        st.caption(text.PRIVACY)  # privacy before selection (§ 6)
        upload = st.file_uploader(
            text.UPLOADER_LABEL,
            type=list(support.VIDEO_TYPES),
            max_upload_size=support.MAX_UPLOAD_MB,
            key=f"video_{state.upload_round}",
        )
        # A click is already in session state when this run starts, so the one button is
        # drawn disabled for the whole analysis (criterion 3). A second, disabled copy under
        # another key would leave the clicked one on the page as an enabled stale element
        # until the run ends (plan 005 QA finding 1). No callback: see plan 004 QA finding 1.
        clicked = upload is not None and bool(state.get("analyse", False))
        st.button(text.BUTTON, type="primary", disabled=upload is None or clicked, key="analyse")
    try:
        if upload is not None:
            state.pop("outcome", None)  # a new video replaces the previous result
        if not clicked:
            return
        st.caption(text.RUNNING_CAPTION)
        ctx = get_script_run_ctx()
        try:
            if ctx is None or upload is None:  # not reachable under `streamlit run`
                state.outcome = error(text.ERROR_UNREADABLE)
            else:
                # Drop the upload from Streamlit's server memory however the analysis ends.
                with support.released_upload(ctx.uploaded_file_mgr, ctx.session_id, upload.file_id):
                    state.outcome = run_analysis(upload)
        finally:
            # A new uploader key also clears the widget in the browser (criterion 10).
            state.upload_round += 1
    finally:
        if upload is not None:
            upload.close()
    st.rerun()


st.set_page_config(page_title=text.PAGE_TITLE, page_icon=":material/face:", layout="centered")
state = st.session_state
state.setdefault("upload_round", 0)
remove_stale_temp()

# Design guide § 5 reading order: header, upload step, progress (while running), result, notes,
# why, about.
st.title(text.PAGE_TITLE)
st.markdown(text.INTRO)
st.caption(text.METHOD_CREDIT)

upload_and_analyse()

outcome = state.get("outcome")
if outcome is not None:
    show_outcome(outcome)

show_about()
