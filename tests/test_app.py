"""AppTest smoke tests of app.py with the face model and detector stubbed (plan 004 T3).

Videos are synthetic grey frames (no people); the stub face model returns made-up embeddings.
"""

from __future__ import annotations

import gc
import io
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from deepfake_detector import analyze, app_support, app_text, cache, weights
from deepfake_detector.faces import CPU, CUDA, FrameResult
from deepfake_detector.filters import FaceObservation
from deepfake_detector.video import Frame

from .conftest import MakeVideo

APP = Path(__file__).resolve().parents[1] / "app.py"
TIMEOUT = 60
META: dict[str, Any] = {
    "spec_version": 1,
    "trained_at": "2026-12-01T05:28:05+00:00",
    "model_sha256": weights.BUFFALO_L_SHA256,
    "feature_table_sha256": "0" * 64,
    "n_train": {"original": 147, "Deepfakes": 149},
    "cv_summary": {"accuracy": {"mean": 0.777, "std": 0.036}},
}


class StubFaceModel:
    """Keeps even grey levels with a level-seeded embedding, like tests/test_analyze.py."""

    providers: ClassVar[dict[str, str]] = {"detection": CUDA, "recognition": CUDA}
    mode = "varied"

    def __init__(self, models_dir: Path, prefer_gpu: bool = True) -> None:
        pass

    def analyse(self, frame: Frame) -> FrameResult:
        lv = round(float(frame.mean()) / 10)
        if self.mode == "no_face" or lv % 2:
            return FrameResult("no_face", None, None)
        seed = 0 if self.mode == "same" else lv
        e = np.random.default_rng(seed).normal(size=cache.EMBEDDING_DIM) + 3.0
        return FrameResult(
            None, FaceObservation(0.9, 0.0, 0.0, 0.0), (e / np.linalg.norm(e)).astype(np.float32)
        )


@pytest.fixture(autouse=True)
def fresh_caches() -> Iterator[None]:
    st.cache_resource.clear()
    StubFaceModel.mode = "varied"
    StubFaceModel.providers = {"detection": CUDA, "recognition": CUDA}
    yield
    st.cache_resource.clear()


def detector(status: str = app_support.MODEL_OK) -> app_support.Detector:
    ok = status == app_support.MODEL_OK
    return app_support.Detector(status, object() if ok else None, META if ok else None)


def run_app(
    upload: bytes | None,
    *,
    name: str = "clip.avi",
    det: app_support.Detector | None = None,
    p: float = 0.8,
    face_model: Any = StubFaceModel,
    reference: Any = None,
) -> AppTest:
    """Start the app, upload ``upload`` (if any), press Analyse, return the finished page."""
    with (
        patch("deepfake_detector.app_support.load_detector", return_value=det or detector()),
        patch("deepfake_detector.app_support.predict", return_value=p),
        patch("deepfake_detector.app_support.load_reference", return_value=reference),
        patch("deepfake_detector.faces.FaceModel", face_model),
    ):
        at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
        assert not at.exception
        if upload is not None:
            at.file_uploader[0].upload(name, upload).run()
            at.button(key="analyse").click().run()
    assert not at.exception
    return at


def texts(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [e.value for e in at.subheader] + [e.value for e in at.error]
    parts += [e.value for e in at.info] + [e.value for e in at.warning]
    return "\n".join(str(p) for p in parts)


def video_bytes(make_video: MakeVideo, frames: int = 120) -> bytes:
    return make_video("clip.avi", frames).read_bytes()


def test_start_page_has_copy_and_disabled_button() -> None:
    at = run_app(None)
    assert at.title[0].value == app_text.PAGE_TITLE
    assert app_text.INTRO in texts(at) and app_text.PRIVACY in texts(at)
    assert at.file_uploader[0].label == app_text.UPLOADER_LABEL
    assert at.button(key="analyse").disabled
    assert not at.error


def test_result_page(make_video: MakeVideo) -> None:
    at = run_app(video_bytes(make_video), p=0.8)
    page = texts(at)
    assert "80 % estimated chance that this is a deepfake" in page
    assert app_text.LEAN_DEEPFAKE in page and app_text.UNDER_LEAN in page
    assert "60 of 120 frames usable (4.8 s of video)" in page
    assert "296 FaceForensics++ videos" in page and "about 78 %" in page
    assert app_text.CAVEAT_LARGEST_FACE in page
    assert "Short video: 60 usable frames" in page
    assert app_text.REFERENCE_HIDDEN in page  # no training table in this test
    assert not at.error
    assert at.get("download_button")
    # The browser-side widget was reset (new key); the server-side copy is checked in
    # test_upload_released_from_streamlit_storage.
    assert at.file_uploader[0].value is None
    assert "outcome" in at.session_state
    outcome = at.session_state["outcome"]
    assert set(outcome) == {"analysis", "p", "cpu", "temp_left"}
    assert outcome["temp_left"] is False


def test_result_with_training_reference(make_video: MakeVideo) -> None:
    import pandas as pd

    reference = pd.DataFrame(
        [
            (s, f, float(i))
            for i, f in enumerate(app_support.FEATURE_NAMES)
            for s in ("real", "deepfake")
        ],
        columns=["subset", "feature", "value"],
    )
    at = run_app(video_bytes(make_video), reference=reference)
    assert app_text.FEATURE_CHART_CAPTION in texts(at)
    assert app_text.REFERENCE_HIDDEN not in texts(at)
    assert len(at.dataframe[-1].value) == 9  # plan 005: the histogram table comes first


def test_cpu_notice(make_video: MakeVideo) -> None:
    StubFaceModel.providers = {"detection": CPU, "recognition": CPU}
    at = run_app(video_bytes(make_video))
    assert app_text.NOTICE_CPU in texts(at)


@pytest.mark.parametrize(
    ("content", "name"), [(b"not a video\n" * 30, "fake.mp4"), (b"", "empty.mp4")]
)
def test_unreadable_upload(content: bytes, name: str) -> None:
    at = run_app(content, name=name)
    assert [e.value for e in at.error] == [app_text.ERROR_UNREADABLE]
    assert at.file_uploader[0].value is None  # usable for the next upload


def test_too_few_frames(make_video: MakeVideo) -> None:
    StubFaceModel.mode = "no_face"
    at = run_app(video_bytes(make_video, 60))
    assert [e.value for e in at.error] == [app_text.ERROR_TOO_FEW.format(kept="0")]


def test_degenerate(make_video: MakeVideo) -> None:
    StubFaceModel.mode = "same"
    at = run_app(video_bytes(make_video, 120))
    assert [e.value for e in at.error] == [app_text.ERROR_DEGENERATE]


def test_too_long(make_video: MakeVideo) -> None:
    with (
        patch.object(analyze, "MAX_FRAMES", 50),
        patch.object(
            analyze.analyze_video, "__kwdefaults__", {"max_frames": 50, "on_progress": None}
        ),
    ):
        at = run_app(video_bytes(make_video, 51))
    assert [e.value for e in at.error] == [app_text.ERROR_TOO_LONG]


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (app_support.MODEL_MISSING, app_text.ERROR_MODEL_MISSING),
        (app_support.MODEL_REFUSED, app_text.ERROR_MODEL_REFUSED),
    ],
)
def test_model_errors(make_video: MakeVideo, status: str, message: str) -> None:
    at = run_app(video_bytes(make_video), det=detector(status))
    assert [e.value for e in at.error] == [message]


@pytest.mark.parametrize(
    ("message", "download"),
    [
        (app_text.ERROR_MODEL_MISSING, "deepfake_detector.detector fetch`"),
        (app_text.ERROR_MODEL_REFUSED, "deepfake_detector.detector fetch --force`"),
    ],
)
def test_model_errors_name_the_download_before_training(message: str, download: str) -> None:
    # Plan 006 open question 1: a new user without the dataset is sent to the release first.
    assert message.index(download) < message.index("deepfake_detector.train`")


def test_weights_missing(make_video: MakeVideo) -> None:
    def broken(models_dir: Path, prefer_gpu: bool = True) -> None:
        raise weights.WeightsError("missing")

    at = run_app(video_bytes(make_video), face_model=broken)
    assert [e.value for e in at.error] == [app_text.ERROR_WEIGHTS_MISSING]


def test_no_temp_folder_left(make_video: MakeVideo) -> None:
    def ours() -> set[str]:
        root = Path(tempfile.gettempdir())
        return {p.name for p in root.glob(f"{app_support.TEMP_PREFIX}*")}

    before = ours()
    run_app(video_bytes(make_video))
    run_app(b"junk", name="junk.mp4")
    assert ours() == before


def test_face_model_start_failure(make_video: MakeVideo) -> None:
    def broken(models_dir: Path, prefer_gpu: bool = True) -> None:
        raise RuntimeError("CUDA DLL failed")  # not a WeightsError

    at = run_app(video_bytes(make_video), face_model=broken)
    assert [e.value for e in at.error] == [app_text.ERROR_FACE_MODEL]
    assert at.file_uploader[0].value is None  # reset in the finally


def test_temp_left_notice(make_video: MakeVideo, monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[Path] = []
    real_remove = app_support.remove_folder

    def cannot_remove(folder: Path) -> bool:
        created.append(folder)
        return False

    monkeypatch.setattr(app_support, "remove_folder", cannot_remove)
    at = run_app(video_bytes(make_video))
    assert [w.value for w in at.warning if w.value == app_text.NOTICE_TEMP_LEFT]
    assert "80 % estimated chance" in texts(at)  # the finished result is kept
    for folder in created:
        real_remove(folder)


def test_upload_released_from_streamlit_storage(make_video: MakeVideo) -> None:
    """Review r1 finding 1: after Analyse, Streamlit's file manager no longer holds the bytes."""
    real = app_support.released_upload
    seen: list[bool] = []

    @contextmanager
    def spy(manager: Any, session_id: str, file_id: str) -> Iterator[None]:
        assert manager.get_files(session_id, [file_id])  # held during the analysis
        with real(manager, session_id, file_id):
            yield
        seen.append(manager.get_files(session_id, [file_id]) == [])

    with patch("deepfake_detector.app_support.released_upload", spy):
        run_app(video_bytes(make_video))
        run_app(b"junk", name="junk.mp4")
    assert seen == [True, True]


def open_copies(size: int) -> int:
    """Open BytesIO objects (UploadedFile is one) holding exactly ``size`` bytes."""
    gc.collect()
    return sum(
        1
        for o in gc.get_objects()
        if isinstance(o, io.BytesIO) and not o.closed and len(o.getbuffer()) == size
    )


@pytest.mark.parametrize("kind", ["video", "unreadable"])
def test_no_copy_of_the_upload_survives_analyses(make_video: MakeVideo, kind: str) -> None:
    """QA finding 1 (plan 004 QA, Q11): each analysed video stayed in memory through old script
    globals kept alive by the uploader callback. After three analyses, successful or failed
    (review r3 #9), only the test harness's own staged copy may remain open."""
    if kind == "video":
        data, name = video_bytes(make_video, 130), "clip{}.avi"
    else:
        data, name = b"not a video\n" * 5000, "junk{}.mp4"
    with (
        patch("deepfake_detector.app_support.load_detector", return_value=detector()),
        patch("deepfake_detector.app_support.predict", return_value=0.8),
        patch("deepfake_detector.app_support.load_reference", return_value=None),
        patch("deepfake_detector.faces.FaceModel", StubFaceModel),
    ):
        at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
        for i in range(3):
            at.file_uploader[0].upload(name.format(i), data).run()
            at.button(key="analyse").click().run()
            assert not at.exception
            if kind == "unreadable":
                assert [e.value for e in at.error] == [app_text.ERROR_UNREADABLE]
    assert open_copies(len(data)) <= 1


# --- plan 005: design guide layout (criteria 2-6, 8, 9) ---------------------------------------


def kinds(at: AppTest) -> list[str]:
    """Element types of the page in document order (nested blocks included)."""
    found: list[str] = []

    def walk(node: Any) -> None:
        for child in getattr(node, "children", {}).values():
            found.append(str(getattr(child, "type", "")))
            walk(child)

    walk(at.main)
    return found


def test_start_page_follows_the_design_guide() -> None:
    at = run_app(None)
    assert app_text.METHOD_CREDIT in [c.value for c in at.caption]
    assert [h.value for h in at.header] == [app_text.UPLOAD_HEADING]
    assert [e.label for e in at.expander] == [app_text.ABOUT_TITLE]
    assert at.expander[0].proto.expanded is False  # collapsed
    about = at.expander[0].markdown[0].value
    assert about == app_text.ABOUT_TEXT.format(n_train=296, cv_accuracy=78)  # from META
    assert not at.sidebar.children


def test_result_page_sections_in_order(make_video: MakeVideo) -> None:
    at = run_app(video_bytes(make_video), p=0.8)
    assert [h.value for h in at.header] == [
        app_text.UPLOAD_HEADING,
        app_text.RESULT_HEADING,
        app_text.NOTES_HEADING,
        app_text.WHY_HEADING,
    ]
    assert [t.label for t in at.tabs] == [
        app_text.TAB_SIMILARITY,
        app_text.TAB_MEASUREMENTS,
        app_text.TAB_TABLE,
    ]
    assert [e.label for e in at.expander] == [
        app_text.HISTOGRAM_TABLE_EXPANDER,
        app_text.ABOUT_TITLE,
    ]
    order = kinds(at)
    # Result block: headline, lean, estimate line, probability scale, then the download.
    assert (
        order.index("subheader") < order.index("vega_lite_chart") < order.index("download_button")
    )
    # Upload step and result are the only bordered containers.
    containers = [
        c for c in at.main.children.values() if getattr(c, "type", "") == "flex_container"
    ]
    assert len(containers) == 2
    assert [b.proto.flex_container.border for b in containers] == [True, True]
    # The histogram is the first tab.
    assert at.tabs[0].get("vega_lite_chart")
    assert at.tabs[2].dataframe[0].value.shape[0] == 9


def test_result_is_in_text_ink_with_notes_after_it(make_video: MakeVideo) -> None:
    at = run_app(video_bytes(make_video), p=0.8)
    assert not at.success and not at.info and not at.error  # no colour on the result
    markdown = [m.value for m in at.markdown]
    assert app_text.UNDER_LEAN in markdown
    frames = next(i for i, m in enumerate(markdown) if m.startswith("60 of 120 frames usable"))
    training = next(i for i, m in enumerate(markdown) if m.startswith("The model learned from"))
    assert frames < training
    assert markdown[training + 1] == app_text.CAVEAT_LARGEST_FACE  # plain text, no info icon
    assert next(w.value for w in at.warning).startswith("Short video:")


def test_errors_take_the_result_place(make_video: MakeVideo) -> None:
    at = run_app(b"not a video\n" * 30, name="fake.mp4")
    assert [h.value for h in at.header] == [app_text.UPLOAD_HEADING, app_text.RESULT_HEADING]
    assert [e.value for e in at.error] == [app_text.ERROR_UNREADABLE]
    assert "vega_lite_chart" not in kinds(at)
    assert not at.tabs and not at.warning
    assert [e.label for e in at.expander] == [app_text.ABOUT_TITLE]
    assert at.file_uploader[0].value is None  # the upload step stays usable


def test_button_disabled_while_the_analysis_runs(make_video: MakeVideo) -> None:
    """Stop in the middle of the analysis: the page then shows what it showed while running
    (criterion 3), and the temp copy is gone (plan 004 cleanup unchanged)."""
    from streamlit.runtime.scriptrunner_utils.exceptions import StopException

    def ours() -> set[str]:
        return {p.name for p in Path(tempfile.gettempdir()).glob(f"{app_support.TEMP_PREFIX}*")}

    class StoppedFaceModel(StubFaceModel):
        def analyse(self, frame: Frame) -> FrameResult:
            raise StopException()

    before = ours()
    with (
        patch("deepfake_detector.app_support.load_detector", return_value=detector()),
        patch("deepfake_detector.app_support.load_reference", return_value=None),
        patch("deepfake_detector.faces.FaceModel", StoppedFaceModel),
    ):
        at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
        at.file_uploader[0].upload("clip.avi", video_bytes(make_video)).run()
        at.button(key="analyse").click().run()
    # One button, the clicked one, disabled (QA finding 1: no second copy under another key).
    assert [(b.key, b.disabled) for b in at.button] == [("analyse", True)]
    assert app_text.RUNNING_CAPTION in [c.value for c in at.caption]
    assert "outcome" not in at.session_state
    assert ours() == before
