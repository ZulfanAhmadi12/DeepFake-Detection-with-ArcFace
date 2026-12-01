"""Design tokens, chart style and the probability scale (plan 005 T1, T2; criteria 1, 4, 7, 10,
12). Synthetic numbers only."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from deepfake_detector import app_charts as charts
from deepfake_detector import app_support, app_text, result
from deepfake_detector.features import FEATURE_NAMES
from deepfake_detector.figures import FAKE, REAL, VIOLET

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".streamlit" / "config.toml"


def theme() -> dict[str, Any]:
    with CONFIG.open("rb") as f:
        return dict(tomllib.load(f)["theme"])


# --- theme (criterion 1) ---------------------------------------------------------------------


def test_theme_uses_the_design_tokens() -> None:
    t = theme()
    assert t["base"] == "light"
    assert t["primaryColor"] == charts.PRIMARY
    assert t["backgroundColor"] == charts.CANVAS
    assert t["secondaryBackgroundColor"] == charts.SURFACE_SUBTLE
    assert t["textColor"] == charts.TEXT
    assert t["borderColor"] == charts.BORDER
    assert t["linkColor"] == charts.LINK and t["linkUnderline"] is True
    assert (t["blueTextColor"], t["blueBackgroundColor"]) == charts.INFO
    assert (t["yellowTextColor"], t["yellowBackgroundColor"]) == charts.WARNING
    assert (t["redTextColor"], t["redBackgroundColor"]) == charts.ERROR
    assert (t["greenTextColor"], t["greenBackgroundColor"]) == charts.SUCCESS
    assert t["baseRadius"] == "8px"
    # § 3 stack, no remote font (a "name:url" entry would download it).
    assert t["font"].split(", ")[0] == "Inter" and t["font"].endswith("sans-serif")
    assert "http" not in t["font"] and "fontFaces" not in t


def test_theme_is_light_only_and_other_sections_unchanged() -> None:
    with CONFIG.open("rb") as f:
        config = tomllib.load(f)
    assert set(config["theme"]) & {"light", "dark", "sidebar"} == set()
    assert config["server"] == {"address": "localhost", "headless": True, "maxUploadSize": 200}
    assert config["browser"] == {"gatherUsageStats": False}
    assert config["client"] == {"showErrorDetails": "none"}


def test_ui_chrome_has_no_data_colours() -> None:
    """Blue, orange and violet mean real, deepfake and the similarity histogram (criterion 12)."""
    data = {c.lower() for c in (REAL, FAKE, VIOLET)}
    hexes = {v.lower() for v in theme().values() if isinstance(v, str) and v.startswith("#")}
    assert hexes & data == set()


# --- contrast (criterion 10) -----------------------------------------------------------------


def luminance(hex_colour: str) -> float:
    channels = [int(hex_colour.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


TEXT_PAIRS = [
    (charts.TEXT, charts.CANVAS),
    (charts.TEXT, charts.SURFACE_SUBTLE),
    (charts.TEXT_SECONDARY, charts.CANVAS),
    (charts.TEXT_SECONDARY, charts.SURFACE_SUBTLE),
    (charts.TEXT_MUTED, charts.CANVAS),
    (charts.LINK, charts.CANVAS),
    (charts.CANVAS, charts.PRIMARY),  # primary button label
    (charts.CANVAS, charts.PRIMARY_HOVER),
    charts.SUCCESS,
    charts.WARNING,
    charts.ERROR,
    charts.INFO,
    (charts.TEXT, "#F1F5F9"),  # code in error texts
    (charts.TEXT_SECONDARY, charts.ZONE_SIDE),  # zone labels on the scale
    (charts.TEXT_SECONDARY, charts.ZONE_MIDDLE),
    (charts.TEXT, charts.ZONE_SIDE),  # marker label and line
    (charts.TEXT, charts.ZONE_MIDDLE),
]


@pytest.mark.parametrize(("fg", "bg"), TEXT_PAIRS)
def test_text_pairs_pass_wcag_aa(fg: str, bg: str) -> None:
    assert contrast(fg, bg) >= 4.5


def test_focus_and_marks_pass_non_text_contrast() -> None:
    assert contrast(charts.PRIMARY, charts.CANVAS) >= 3  # focus ring and selected tab
    assert contrast(charts.TEXT, charts.ZONE_MIDDLE) >= 3  # the scale marker


# --- shared chart style (criterion 7) --------------------------------------------------------


def app_chart_specs() -> dict[str, dict[str, Any]]:
    counts = np.zeros(60, dtype=np.int64)
    counts[-5:] = [1, 2, 5, 20, 100]
    values = np.arange(9, dtype=np.float64)
    reference = pd.DataFrame(
        [(s, f, float(i)) for i, f in enumerate(FEATURE_NAMES) for s in ("real", "deepfake")],
        columns=["subset", "feature", "value"],
    )
    return {
        "histogram": app_support.histogram_chart(3, counts).to_dict(),
        "features": app_support.feature_chart(values, reference).to_dict(),
        "scale": charts.probability_scale(0.42).to_dict(),
    }


@pytest.mark.parametrize("name", ["histogram", "features", "scale"])
def test_every_app_chart_has_the_shared_style(name: str) -> None:
    config = app_chart_specs()[name]["config"]
    assert config["font"] == charts.FONT
    axis = config["axis"]
    assert axis["labelColor"] == axis["titleColor"] == charts.TEXT_SECONDARY
    assert axis["gridColor"] == axis["domainColor"] == charts.BORDER
    assert axis["labelFontSize"] == 12
    assert config["view"]["stroke"] is None


def test_histogram_table_view() -> None:
    counts = np.zeros(60, dtype=np.int64)
    counts[-1] = 7
    table = app_support.histogram_table(3, counts)
    assert list(table.columns) == ["from", "to", "frame pairs", "share (%)"]
    assert len(table) == 60
    assert table["frame pairs"].sum() == 7
    assert table["share (%)"].iloc[-1] == 70.0  # 7 of 10 pairs (3 below 0.4 count in the total)


# --- probability scale (criterion 4) ---------------------------------------------------------


def test_zones_come_from_the_lean_bands(monkeypatch: pytest.MonkeyPatch) -> None:
    zones = charts.scale_zones()
    assert list(zones["start"]) == [0, result.LEAN_REAL_BELOW, result.LEAN_DEEPFAKE_ABOVE]
    assert list(zones["end"]) == [result.LEAN_REAL_BELOW, result.LEAN_DEEPFAKE_ABOVE, 100]
    assert list(zones["label"]) == [
        app_text.SCALE_ZONE_REAL,
        app_text.SCALE_ZONE_UNCERTAIN,
        app_text.SCALE_ZONE_DEEPFAKE,
    ]
    monkeypatch.setattr(result, "LEAN_REAL_BELOW", 30)  # not retyped: follows the constant
    assert charts.scale_zones()["end"].iloc[0] == 30


@pytest.mark.parametrize(
    ("p", "shown", "zone", "align"),
    [
        (0.0, 0, app_text.SCALE_ZONE_REAL, "left"),
        (0.344, 34, app_text.SCALE_ZONE_REAL, "center"),
        (0.35, 35, app_text.SCALE_ZONE_UNCERTAIN, "center"),  # on the edge: band rule
        (0.65, 65, app_text.SCALE_ZONE_UNCERTAIN, "center"),
        (0.655, 66, app_text.SCALE_ZONE_DEEPFAKE, "center"),
        (1.0, 100, app_text.SCALE_ZONE_DEEPFAKE, "right"),
    ],
)
def test_marker(p: float, shown: int, zone: str, align: str) -> None:
    marker = charts.scale_marker(p).iloc[0]
    assert marker["shown"] == shown
    assert marker["label"] == f"{shown} %"
    assert marker["zone"] == zone == charts.ZONE_LABEL[result.lean(p)]
    assert marker["align"] == align
    assert charts.scale_alt(p) == app_text.SCALE_ALT.format(p=shown, zone=zone)


def test_scale_is_neutral() -> None:
    spec = json.dumps(charts.probability_scale(0.9).to_dict()).lower()
    for colour in (REAL, FAKE, VIOLET, *charts.SUCCESS, *charts.ERROR):
        assert colour.lower() not in spec
    zones = charts.scale_zones()
    assert list(zones["fill"]) == ["#F1F5F9", "#E2E8F0", "#F1F5F9"]  # § 6 neutral greys
    assert '"domain": [0, 100]' in spec


# --- rules (criterion 12) --------------------------------------------------------------------

UI_FILES = [
    ROOT / "app.py",
    ROOT / "src" / "deepfake_detector" / "app_support.py",
    ROOT / "src" / "deepfake_detector" / "app_charts.py",
    ROOT / "src" / "deepfake_detector" / "app_text.py",
    CONFIG,
]


@pytest.mark.parametrize("path", UI_FILES, ids=lambda p: p.name)
def test_no_custom_html_css_or_remote_assets(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    for forbidden in ("unsafe_allow_html", "st.html", "<style", "components.v1", "st.iframe"):
        assert forbidden not in source
    assert not re.search(r"https?://", source)


def test_marker_never_covers_a_zone_label() -> None:
    """QA finding 2: the marker line crossed the "uncertain" label at 50 %. Zone labels sit
    below the rule's lowest point on the shared y scale, at every marker position."""
    for p in (0.0, 0.175, 0.5, 0.825, 1.0):
        bands, zone_labels, rule, label = charts.probability_scale(p).to_dict()["layer"]
        assert zone_labels["mark"]["type"] == "text" and rule["mark"]["type"] == "rule"
        label_y = zone_labels["encoding"]["y"]["datum"]
        assert label_y < rule["encoding"]["y"]["datum"] < rule["encoding"]["y2"]["datum"]
        assert label_y < bands["encoding"]["y"]["datum"]
        assert label["encoding"]["y"]["datum"] > rule["encoding"]["y2"]["datum"]
