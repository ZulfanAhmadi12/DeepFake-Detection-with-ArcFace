"""Design tokens, the shared chart style and the probability scale of the app (plan 005, R14).

The values are the tokens of ``docs/engineering/design-system.md`` § 2-3. The Streamlit theme
in ``.streamlit/config.toml`` repeats the UI tokens (TOML cannot import Python); a test keeps
the two equal. Data colours (real, deepfake, violet, this-video ink) stay in ``figures.py``
and are never used for UI chrome. No Streamlit calls here, so everything is testable.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Literal, TypeVar

import altair as alt
import pandas as pd

from . import app_text, result

# § 2 colour tokens.
CANVAS = "#FFFFFF"
SURFACE_SUBTLE = "#F8FAFC"
BORDER = "#E2E8F0"
BORDER_STRONG = "#CBD5E1"
TEXT = "#0F172A"
TEXT_SECONDARY = "#475569"
TEXT_MUTED = "#64748B"
PRIMARY = "#0F172A"
PRIMARY_HOVER = "#1E293B"
LINK = "#334155"
SUCCESS = ("#12613E", "#ECFDF3")  # (text, background)
WARNING = ("#8A3B0B", "#FFF7ED")
ERROR = ("#912018", "#FEF3F2")
INFO = ("#334155", "#F1F5F9")

# § 3 type: Inter when installed, else the system stack; never downloaded.
FONT = '"Inter", "Segoe UI", system-ui, -apple-system, Roboto, Arial, sans-serif'
CHART_LABEL_PX = 12

# § 6 probability scale: three neutral zones, an ink marker.
ZONE_SIDE = "#F1F5F9"
ZONE_MIDDLE = "#E2E8F0"
ZONE_LABEL = {
    result.LEAN_REAL: app_text.SCALE_ZONE_REAL,
    result.LEAN_UNCERTAIN: app_text.SCALE_ZONE_UNCERTAIN,
    result.LEAN_DEEPFAKE: app_text.SCALE_ZONE_DEEPFAKE,
}
SCALE_HEIGHT = 104
"""Whole chart height in px; Streamlit fits the chart, axis labels included, into it."""
_Y = alt.Scale(domain=[0, 10], nice=False)
"""Vertical layout on a fixed 0-10 scale (bottom to top), so the marks follow the plot height
that the fit leaves: zone labels 1.2 (below the bar, where the marker never reaches: plan 005
QA finding 2), rule 3.0-8.0, bar 3.4-7.6, marker label from 8.3 up."""
_RULE, _BAR, _ZONE_LABEL_Y, _MARKER_LABEL_Y = (3.0, 8.0), (3.4, 7.6), 1.2, 8.3
EDGE_PERCENT = 6
"""A marker label this close to 0 or 100 % is aligned inwards so it stays inside the scale."""

Align = Literal["left", "center", "right"]
ChartT = TypeVar("ChartT", alt.Chart, alt.LayerChart, alt.FacetChart)


def chart_theme(chart: ChartT) -> ChartT:
    """The one chart style of the app (plan 005 criterion 7): § 3 font, 12 px labels, axes and
    labels in text-secondary, grid and axis lines in border, no chart border. Every app chart
    goes through this function; marks keep their own data colours and tooltips."""
    styled: ChartT = (
        chart.configure(font=FONT, background=CANVAS)
        .configure_axis(
            labelColor=TEXT_SECONDARY,
            titleColor=TEXT_SECONDARY,
            labelFontSize=CHART_LABEL_PX,
            titleFontSize=CHART_LABEL_PX,
            titleFontWeight="normal",
            gridColor=BORDER,
            domainColor=BORDER,
            tickColor=BORDER,
        )
        .configure_legend(
            labelColor=TEXT_SECONDARY,
            titleColor=TEXT_SECONDARY,
            labelFontSize=CHART_LABEL_PX,
            titleFontSize=CHART_LABEL_PX,
        )
        .configure_header(
            labelColor=TEXT_SECONDARY,
            titleColor=TEXT_SECONDARY,
            labelFontSize=CHART_LABEL_PX,
            titleFontSize=CHART_LABEL_PX,
        )
        .configure_view(stroke=None)
    )
    return styled


def scale_zones() -> pd.DataFrame:
    """The three zones of the probability scale, with edges taken from the lean bands in
    ``result.py`` (below 35 / 35-65 / above 65 on the shown percent), never retyped."""
    edges = [0, result.LEAN_REAL_BELOW, result.LEAN_DEEPFAKE_ABOVE, 100]
    leans = [result.LEAN_REAL, result.LEAN_UNCERTAIN, result.LEAN_DEEPFAKE]
    return pd.DataFrame(
        {
            "start": edges[:-1],
            "end": edges[1:],
            "mid": [(a + b) / 2 for a, b in pairwise(edges)],
            "lean": leans,
            "label": [ZONE_LABEL[lean] for lean in leans],
            "fill": [ZONE_SIDE, ZONE_MIDDLE, ZONE_SIDE],
        }
    )


def scale_marker(p: float) -> pd.DataFrame:
    """The marker row for P(deepfake) ``p``: the shown whole percent, its zone label (from the
    same band rule as the lean text) and an inward text alignment near the ends."""
    shown = result.percent(p)
    align: Align
    if shown < EDGE_PERCENT:
        align = "left"
    elif shown > 100 - EDGE_PERCENT:
        align = "right"
    else:
        align = "center"
    return pd.DataFrame(
        {
            "shown": [shown],
            "label": [f"{shown} %"],
            "zone": [ZONE_LABEL[result.lean(p)]],
            "align": [align],
        }
    )


def scale_alt(p: float) -> str:
    """Alt text of the probability scale (§ New copy)."""
    marker = scale_marker(p).iloc[0]
    return app_text.SCALE_ALT.format(p=marker["shown"], zone=marker["zone"])


def probability_scale(p: float) -> alt.LayerChart:
    """Horizontal 0-100 % scale with three neutral zones, direct zone labels and an ink marker
    with the shown percent (design guide § 6). No red/green, no blue/orange."""
    zones = scale_zones()
    marker = scale_marker(p)
    domain = alt.Scale(domain=[0, 100], nice=False)
    axis = alt.Axis(
        values=[0, result.LEAN_REAL_BELOW, result.LEAN_DEEPFAKE_ABOVE, 100],
        labelExpr="datum.value + ' %'",
        title=None,
        grid=False,
        domain=False,
        ticks=False,
        labelPadding=4,
    )
    bands = (
        alt.Chart(zones)
        .mark_rect(stroke=CANVAS, strokeWidth=2)
        .encode(
            x=alt.X("start:Q", scale=domain, axis=axis),
            x2="end:Q",
            y=alt.YDatum(_BAR[0], scale=_Y, axis=None),
            y2=alt.Y2Datum(_BAR[1]),
            color=alt.Color("fill:N", scale=None, legend=None),
            tooltip=[alt.Tooltip("label:N", title="zone")],
        )
    )
    zone_labels = (
        alt.Chart(zones)
        .mark_text(color=TEXT_SECONDARY, fontSize=CHART_LABEL_PX, baseline="middle")
        .encode(
            x=alt.X("mid:Q", scale=domain, axis=axis),
            y=alt.YDatum(_ZONE_LABEL_Y, scale=_Y, axis=None),
            text="label:N",
        )
    )
    tooltip = [alt.Tooltip("label:N", title="shown"), alt.Tooltip("zone:N", title="zone")]
    rule = (
        alt.Chart(marker)
        .mark_rule(color=TEXT, strokeWidth=3)
        .encode(
            x=alt.X("shown:Q", scale=domain, axis=axis),
            y=alt.YDatum(_RULE[0], scale=_Y, axis=None),
            y2=alt.Y2Datum(_RULE[1]),
            tooltip=tooltip,
        )
    )
    align: Align = marker["align"].iloc[0]
    label = (
        alt.Chart(marker)
        .mark_text(color=TEXT, fontSize=14, fontWeight="bold", baseline="bottom", align=align)
        .encode(
            x=alt.X("shown:Q", scale=domain, axis=axis),
            y=alt.YDatum(_MARKER_LABEL_Y, scale=_Y, axis=None),
            text="label:N",
        )
    )
    chart = alt.LayerChart(layer=[bands, zone_labels, rule, label])
    return chart_theme(chart.properties(height=SCALE_HEIGHT))
