"""Altair charts for the app, drawn in the app's light or dark theme.

Streamlit's chart theme already sets transparent backgrounds and text colours;
the few colours chosen here (grid lines, empty cells, risk scale) come from
`palette()`, which follows the viewer's current theme.
"""
import altair as alt
import pandas as pd
import streamlit as st

BLUE, ORANGE, GREY, MINE_RED = "#3d8ef0", "#f08a24", "#9aa4b1", "#e5484d"
SOIL_COLORS = ["#f3d39b", "#a87e4f", "#ddd6c1", "#c9a066", "#6f5232", "#b4ad96"]


def palette(dark: bool | None = None) -> dict:
    """Colours that depend on the theme ('light' unless the viewer uses dark mode)."""
    if dark is None:
        dark = st.context.theme.type == "dark"
    if dark:
        return {"bg": "#0e1117", "empty": "#262730", "ink": "#fafafa",
                "risk": ["#1d3047", "#2f78d0", "#9fcbff"], "muted": "#5b6470",
                "strong": "bright"}
    return {"bg": "#ffffff", "empty": "#eef1f4", "ink": "#191919",
            "risk": ["#cce3fd", "#338ced", "#0e3d7e"], "muted": "#b8c4d0",
            "strong": "dark"}


def probability_bars(df: pd.DataFrame, best: str) -> alt.Chart:
    """df: class, probability. The predicted class is highlighted."""
    return alt.Chart(df).mark_bar(cornerRadiusEnd=3, height=20).encode(
        x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), title="Probability",
                axis=alt.Axis(format="%")),
        y=alt.Y("class:N", sort=list(df["class"]), title=None),
        color=alt.condition(alt.datum["class"] == best, alt.value(BLUE),
                            alt.value(palette()["muted"])),
        tooltip=["class", alt.Tooltip("probability:Q", format=".1%")]).properties(height=180)


def why_bars(df: pd.DataFrame) -> alt.LayerChart:
    """df: feature, push (change in probability, may be negative). One fixed-height
    row per input, so each bar always sits on its own label; zero line for reference."""
    bars = alt.Chart(df).mark_bar(cornerRadius=3).encode(
        x=alt.X("push:Q", title="Change in probability vs. a typical reading",
                axis=alt.Axis(format="+%")),
        y=alt.Y("feature:N", sort=list(df["feature"]), title=None,
                scale=alt.Scale(paddingInner=0.3)),
        color=alt.condition(alt.datum.push >= 0, alt.value(BLUE), alt.value(ORANGE)),
        tooltip=["feature", alt.Tooltip("push:Q", format="+.1%")])
    zero = alt.Chart(pd.DataFrame({"push": [0.0]})).mark_rule(color=GREY).encode(x="push:Q")
    return (bars + zero).properties(height=alt.Step(36))


def field_map(df: pd.DataFrame, rows: int) -> alt.LayerChart:
    """Live risk map: empty cells, P(mine) colour, '?' for flagged, circles for
    revealed mines and a square for the detector's current position."""
    pal = palette()
    base = alt.Chart(df).encode(
        x=alt.X("col:O", axis=None), y=alt.Y("row:O", axis=None),
        tooltip=["row", "col", "soil", "prediction", alt.Tooltip("risk:Q", format=".2f"),
                 "flag", "truth"])
    empty = base.transform_filter(~alt.datum.scanned).mark_rect(
        color=pal["empty"], stroke=pal["bg"], strokeWidth=1.5)
    heat = base.transform_filter(alt.datum.scanned).mark_rect(
        stroke=pal["bg"], strokeWidth=1.5).encode(
        color=alt.Color("risk:Q", title="P(mine)", scale=alt.Scale(domain=[0, 1], range=pal["risk"]),
                        legend=alt.Legend(orient="bottom", gradientLength=180, format="%")))
    query = base.transform_filter(alt.datum.flag).mark_text(
        text="?", fontSize=15, fontWeight="bold", color="#f2a600")
    mines = base.transform_filter(alt.datum.mine).mark_point(
        shape="circle", size=180, strokeWidth=3, color=MINE_RED, filled=False)
    head = base.transform_filter(alt.datum.detector).mark_square(
        size=260, color=ORANGE, filled=False, strokeWidth=3)
    return (empty + heat + query + mines + head).properties(height=min(460, 26 * rows))


def soil_map(df: pd.DataFrame, rows: int, soils: list) -> alt.Chart:
    return alt.Chart(df).mark_rect(stroke=palette()["bg"], strokeWidth=1.5).encode(
        x=alt.X("col:O", axis=None), y=alt.Y("row:O", axis=None),
        color=alt.Color("soil:N", title="Soil", scale=alt.Scale(
            domain=soils, range=SOIL_COLORS),
            legend=alt.Legend(orient="bottom", columns=3, labelLimit=0, symbolType="square")),
        tooltip=["soil"]).properties(height=min(460, 26 * rows))


def noise_lines(df: pd.DataFrame, title: str, y_min: float = 0.0) -> alt.Chart:
    """df: model, sigma, value, group ('PI-FT', 'SVM' or 'Other models').
    The y-axis starts at y_min so that small differences are visible."""
    return alt.Chart(df).mark_line(point=True).encode(
        x=alt.X("sigma:Q", title="Added noise (× each input's spread)"),
        y=alt.Y("value:Q", title=title, axis=alt.Axis(format="%"),
                scale=alt.Scale(domainMin=y_min, zero=False)),
        detail="model:N",
        color=alt.Color("group:N", title=None, scale=alt.Scale(
            domain=["PI-FT (physics-informed)", "SVM", "Other models"],
            range=[BLUE, ORANGE, GREY]), legend=alt.Legend(orient="bottom")),
        strokeWidth=alt.condition(alt.datum.group == "Other models", alt.value(1), alt.value(3)),
        opacity=alt.condition(alt.datum.group == "Other models", alt.value(0.45), alt.value(1)),
        tooltip=["model", "sigma", alt.Tooltip("value:Q", format=".1%")]).properties(height=260)


def coverage_lines(df: pd.DataFrame) -> alt.LayerChart:
    """df: model, coverage, accuracy. Dashed rule at 50% coverage."""
    lines = alt.Chart(df).mark_line(strokeWidth=3).encode(
        x=alt.X("coverage:Q", title="Share of readings decided automatically",
                axis=alt.Axis(format="%")),
        y=alt.Y("accuracy:Q", title="Accuracy on those readings", scale=alt.Scale(domain=[0.5, 1]),
                axis=alt.Axis(format="%")),
        color=alt.Color("model:N", title=None, scale=alt.Scale(
            domain=["PI-FT (physics-informed)", "SVM"], range=[BLUE, ORANGE]),
            legend=alt.Legend(orient="bottom")),
        tooltip=["model", alt.Tooltip("coverage:Q", format=".0%"),
                 alt.Tooltip("accuracy:Q", format=".1%")])
    rule = alt.Chart(pd.DataFrame({"coverage": [0.5]})).mark_rule(
        strokeDash=[4, 4], color=GREY).encode(x="coverage:Q")
    return (lines + rule).properties(height=280)


def loso_heatmap(df: pd.DataFrame) -> alt.LayerChart:
    """df: model, soil, accuracy (long format)."""
    pal = palette()
    base = alt.Chart(df).encode(
        x=alt.X("soil:N", title="Soil held out of training", sort=None,
                axis=alt.Axis(labelAngle=-30)),
        y=alt.Y("model:N", title=None, sort=None, axis=alt.Axis(labelLimit=320)))
    cells = base.mark_rect(stroke=pal["bg"], strokeWidth=1).encode(
        color=alt.Color("accuracy:Q", title="Accuracy", legend=alt.Legend(format="%"),
                        scale=alt.Scale(domain=[0.2, 0.9], range=pal["risk"])),
        tooltip=["model", "soil", alt.Tooltip("accuracy:Q", format=".1%")])
    text = base.mark_text(fontSize=11).encode(
        text=alt.Text("accuracy:Q", format=".0%"),
        color=alt.condition(alt.datum.accuracy > 0.55, alt.value(pal["bg"]), alt.value(pal["ink"])))
    return (cells + text).properties(height=340)
