"""F1-07 Streamlit demo for the published test and the four locked models."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from f1_lap_time.data_preparation import load_prepared_data
from f1_lap_time.demo import (
    AGE_TITLE,
    FINAL_TEST_SAMPLE_ROW_ID,
    VALIDATION_SAMPLE_FORM_DEFAULTS,
    VALIDATION_SAMPLE_ROW_ID,
    FinalTestMetrics,
    ModelPredictionResult,
    ModelRunSpec,
    check_tyre_domain,
    lap_form_values,
    load_final_test_release,
    load_form_options,
    load_model_specs,
    load_verified_pipelines,
    observed_tyre_trend,
    parse_and_validate_form_inputs,
    predict_all_models,
    predict_tyre_trend,
)
from f1_lap_time.demo_analysis import sweep_ages
from f1_lap_time.demo_views import (
    category_messages,
    coefficient_view,
    comparison_view,
    domain_view,
    event_view,
    exploration_view,
    final_view,
)

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger(__name__)
MODELS = ["M1", "M2", "M3", "M4"]
MODEL_COLORS = ["#2563EB", "#059669", "#D97706", "#E11D48"]
PRED_TITLE = "Thời gian dự đoán (s)"
MEDIAN_TITLE = "Trung vị thời gian vòng (s)"
FIELDS = (
    ("event_name", "Chặng đua", "EventName"),
    ("lap_number", "Số thứ tự vòng", None),
    ("driver", "Tay đua", "Driver"),
    ("team", "Đội đua", "Team"),
    ("compound", "Loại lốp", "Compound"),
    ("fresh_tyre", "Trạng thái lốp đầu stint", None),
    ("stint", "Số thứ tự stint", None),
    ("prior_tyre_laps", "Tuổi lốp đầu vòng", None),
)
SAAS_FONT = (
    '-apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", '
    '"Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
)
SAAS_MONO = 'ui-monospace, "SF Mono", Menlo, Consolas, monospace'
CSS = """
<style>
:root {
    --bg-grouped: #f2f2f7;
    --bg-cell: #ffffff;
    --bg-elevated: #f9f9fb;
    --label: #000000;
    --label-2: rgba(60, 60, 67, 0.73);
    --separator: rgba(60, 60, 67, 0.16);
    --separator-strong: rgba(60, 60, 67, 0.26);
    --fill-2: rgba(120, 120, 128, 0.12);
    --segment-track: rgba(118, 118, 128, 0.12);
    --accent: #007aff;
    --accent-fill: #0071ec;
    --accent-fill-hover: #0062ce;
    --accent-text: #0062ce;
    --glass-bg: rgba(255, 255, 255, 0.58);
    --glass-border: rgba(255, 255, 255, 0.72);
    --glass-highlight: rgba(255, 255, 255, 0.88);
    --radius-sm: 10px;
    --radius-md: 14px;
    --radius-lg: 22px;
    --ease-sheet: cubic-bezier(0.32, 0.72, 0, 1);
    --apple-font: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    --apple-mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
}

html, body, [data-testid="stAppViewContainer"], .stApp {
    font-family: var(--apple-font);
    color: var(--label);
    background-color: var(--bg-grouped);
    background-image:
        radial-gradient(circle at 10% 4%, rgba(0, 122, 255, 0.08) 0%, transparent 40%),
        radial-gradient(circle at 90% 12%, rgba(52, 199, 89, 0.07) 0%, transparent 36%),
        radial-gradient(circle at 50% 85%, rgba(255, 149, 0, 0.04) 0%, transparent 44%);
    background-attachment: fixed;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
}

.stMainBlockContainer {
    max-width: 72rem;
    padding: 2rem 1.75rem 4rem;
}

[data-testid="stAppDeployButton"] { display: none; }

/* Functional Layer 1: Sticky Top Liquid Glass Toolbar */
[data-testid="stHeader"] {
    background: var(--glass-bg) !important;
    -webkit-backdrop-filter: blur(24px) saturate(180%);
    backdrop-filter: blur(24px) saturate(180%);
    border-bottom: 0.5px solid var(--separator);
    box-shadow: inset 0 -1px 0 rgba(255, 255, 255, 0.5);
}

/* Functional Layer 2: Liquid Glass Hero Frame */
.saas-hero {
    background: rgba(255, 255, 255, 0.64);
    -webkit-backdrop-filter: blur(28px) saturate(180%);
    backdrop-filter: blur(28px) saturate(180%);
    border: 0.5px solid var(--glass-border);
    border-radius: var(--radius-lg);
    padding: 1.75rem 2rem;
    margin-bottom: 1.25rem;
    box-shadow:
        inset 0 1px 0 var(--glass-highlight),
        0 8px 32px rgba(0, 0, 0, 0.05),
        0 1px 2px rgba(0, 0, 0, 0.04);
}
.saas-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-family: var(--apple-mono);
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--accent-text);
    background: rgba(0, 122, 255, 0.09);
    border: 0.5px solid rgba(0, 122, 255, 0.22);
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    margin-bottom: 0.85rem;
}
.saas-hero h1 {
    font-family: var(--apple-font);
    font-size: clamp(1.9rem, 3.2vw, 2.45rem);
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.15;
    margin: 0 0 0.5rem;
    color: var(--label);
}
.saas-subtitle {
    font-size: 1rem;
    line-height: 1.5;
    color: var(--label-2);
    margin: 0 0 1.25rem;
    max-width: 54rem;
}
.saas-highlights {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
}
.saas-pill {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    background: rgba(255, 255, 255, 0.78);
    border: 0.5px solid rgba(60, 60, 67, 0.12);
    border-radius: var(--radius-md);
    padding: 0.75rem 0.95rem;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.9), 0 1px 3px rgba(0, 0, 0, 0.03);
}
.saas-pill-icon {
    flex-shrink: 0;
    width: 34px;
    height: 34px;
    border-radius: var(--radius-sm);
    display: grid;
    place-items: center;
    background: rgba(0, 122, 255, 0.11);
    color: var(--accent-text);
}
.saas-pill-icon--green {
    background: rgba(52, 199, 89, 0.14);
    color: #047857;
}
.saas-pill-icon--amber {
    background: rgba(255, 149, 0, 0.14);
    color: #b45309;
}
.saas-pill-title {
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--label);
    line-height: 1.25;
}
.saas-pill-desc {
    font-size: 0.76rem;
    color: var(--label-2);
    line-height: 1.3;
}

/* Headings inside Content Layer */
.stApp h2, .stApp h3 {
    font-family: var(--apple-font);
    font-weight: 600;
    letter-spacing: -0.015em;
    line-height: 1.25;
    color: var(--label);
}
.stApp h3 {
    font-size: 1.2rem;
    margin-top: 0;
}

/* Content Layer: Standard Opaque Grouped Cards (no glass on content per liquid-glass.md) */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--bg-cell);
    border: 0.5px solid var(--separator) !important;
    border-radius: var(--radius-lg) !important;
    padding: 1.4rem 1.6rem !important;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.03), 0 1px 2px rgba(0, 0, 0, 0.02);
    margin-bottom: 0.5rem;
}

/* Functional Layer 3: Liquid Glass Segmented Control */
[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"],
[data-testid="stRadio"] > div[role="radiogroup"]:has(> label + label) {
    display: inline-flex;
    flex-wrap: wrap;
    gap: 4px;
    background: var(--segment-track);
    -webkit-backdrop-filter: blur(16px) saturate(160%);
    backdrop-filter: blur(16px) saturate(160%);
    border: 0.5px solid rgba(60, 60, 67, 0.12);
    padding: 4px;
    border-radius: 13px;
    width: fit-content;
    max-width: 100%;
}
[data-testid="stRadio"] > div[role="radiogroup"] > label {
    min-height: 38px;
    padding: 0.35rem 0.95rem;
    border-radius: 9px;
    margin: 0 !important;
    cursor: pointer;
    transition: background-color 0.25s var(--ease-sheet), box-shadow 0.25s var(--ease-sheet), transform 0.15s var(--ease-sheet);
}
[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
    background: rgba(255, 255, 255, 0.92);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 1),
        0 2px 6px rgba(0, 0, 0, 0.08),
        0 0 0 0.5px rgba(60, 60, 67, 0.08);
}
[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
    display: none;
}
[data-testid="stRadio"] > div[role="radiogroup"] > label p {
    font-size: 0.9rem;
    font-weight: 500;
    color: var(--label);
}

/* Functional Layer 4: Apple Glass & Prominent Glass Buttons */
[data-testid="stButton"] button {
    min-height: 44px;
    border-radius: 999px;
    font-family: var(--apple-font);
    font-size: 0.9375rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    cursor: pointer;
    padding: 0.5rem 1.45rem;
    transition: transform 0.16s var(--ease-sheet), background-color 0.16s ease, box-shadow 0.16s ease;
}
[data-testid="stButton"] button:active:not(:disabled) {
    transform: scale(0.975);
}
[data-testid="stButton"] button[kind="primary"] {
    background: linear-gradient(180deg, #0a7cff 0%, var(--accent-fill) 100%);
    border: 0.5px solid rgba(0, 98, 206, 0.45);
    color: #ffffff;
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.36),
        0 4px 14px rgba(0, 113, 236, 0.28);
}
[data-testid="stButton"] button[kind="primary"]:hover:not(:disabled) {
    background: linear-gradient(180deg, #0071ec 0%, var(--accent-fill-hover) 100%);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.4),
        0 6px 18px rgba(0, 113, 236, 0.35);
}
[data-testid="stButton"] button[kind="secondary"] {
    background: rgba(255, 255, 255, 0.68);
    -webkit-backdrop-filter: blur(16px) saturate(180%);
    backdrop-filter: blur(16px) saturate(180%);
    border: 0.5px solid rgba(60, 60, 67, 0.18);
    color: var(--accent-text);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.85),
        0 2px 6px rgba(0, 0, 0, 0.05);
}
[data-testid="stButton"] button[kind="secondary"]:hover:not(:disabled) {
    background: rgba(255, 255, 255, 0.88);
}

/* Inputs & Selectboxes */
[data-testid="stSelectbox"] [role="combobox"],
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
    min-height: 44px;
    border-radius: var(--radius-sm);
    font-size: 0.9375rem;
    font-variant-numeric: tabular-nums;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stNumberInput"] [data-baseweb="input"] {
    background-color: var(--bg-cell);
    border-radius: var(--radius-sm);
    border-color: var(--separator-strong);
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within,
[data-testid="stTextInput"] [data-baseweb="input"]:focus-within,
[data-testid="stNumberInput"] [data-baseweb="input"]:focus-within {
    border-color: var(--accent);
    box-shadow: 0 0 0 3px rgba(0, 122, 255, 0.2);
}

/* Academic Metric Cells */
[data-testid="stMetric"] {
    background: var(--bg-elevated);
    border-radius: var(--radius-md);
    padding: 0.95rem 1.15rem;
    border: 0.5px solid rgba(60, 60, 67, 0.12);
}
[data-testid="stMetricLabel"] p {
    white-space: normal;
    font-size: 0.8125rem;
    font-weight: 500;
    color: var(--label-2);
}
[data-testid="stMetricValue"] {
    font-family: var(--apple-mono);
    font-variant-numeric: tabular-nums;
}
[data-testid="stMetricValue"] > div {
    font-size: clamp(1.3rem, 2.5vw, 1.85rem);
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--label);
}

/* Captions, Expanders, Dataframes, Alerts */
[data-testid="stCaptionContainer"] p {
    color: var(--label-2);
    font-size: 0.8125rem;
    line-height: 1.45;
    font-variant-numeric: tabular-nums;
}
[data-testid="stExpander"] {
    border-radius: var(--radius-md);
    border-color: var(--separator);
    background-color: var(--bg-cell);
}
[data-testid="stAlert"] {
    border-radius: var(--radius-md);
}
[data-testid="stDataFrame"] {
    border-radius: var(--radius-md);
    overflow: hidden;
    font-variant-numeric: tabular-nums;
}

/* Keyboard Focus Ring */
button:focus-visible, a:focus-visible, input:focus-visible,
[role="combobox"]:focus-visible, summary:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
}
.stMainBlockContainer :is(button, input, summary, h1, h2, h3) { scroll-margin: 4rem; }
[data-testid="stVegaLiteChart"] :is(.role-axis-label, .role-axis-title, .role-legend-label, .role-legend-title) text {
    fill: currentColor;
}

/* Accessibility: Reduce Transparency, Increase Contrast, Reduce Motion */
@media (prefers-reduced-transparency: reduce) {
    [data-testid="stHeader"],
    .saas-hero,
    [data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"],
    [data-testid="stButton"] button[kind="secondary"] {
        -webkit-backdrop-filter: none !important;
        backdrop-filter: none !important;
        background: var(--bg-cell) !important;
    }
}

@media (prefers-contrast: more) {
    .saas-hero,
    .saas-pill,
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stMetric"] {
        border-width: 1.5px !important;
        border-color: rgba(0, 0, 0, 0.35) !important;
    }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        transition-duration: 0.001ms !important;
        animation-duration: 0.001ms !important;
    }
}

@media (max-width: 48rem) {
    .saas-highlights { grid-template-columns: 1fr; }
    .saas-hero { padding: 1.25rem; border-radius: var(--radius-md); }
    .stMainBlockContainer { padding: 1.25rem 1rem 3rem; }
    [data-testid="stVerticalBlockBorderWrapper"] { padding: 1rem !important; border-radius: var(--radius-md) !important; }
    [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { flex: 1 1 100%; }
}
</style>
"""

HERO_HTML = """
<section class="saas-hero">
  <div class="saas-eyebrow">F1 Telemetry · Linear Regression · 2022–2025</div>
  <h1>Dự đoán vòng đua F1</h1>
  <p class="saas-subtitle">
    Bảng điều khiển phân tích thời gian hoàn thành vòng đua Formula 1 theo giao thức chống rò rỉ dữ liệu:
    tra cứu vòng thật, kiểm thử kịch bản giả định và so sánh bốn mô hình tuyến tính.
  </p>
  <div class="saas-highlights">
    <div class="saas-pill">
      <div class="saas-pill-icon">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>
      </div>
      <div>
        <div class="saas-pill-title">4 Mô hình M1–M4</div>
        <div class="saas-pill-desc">OLS đến Ridge (α = 10)</div>
      </div>
    </div>
    <div class="saas-pill">
      <div class="saas-pill-icon saas-pill-icon--green">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>
      </div>
      <div>
        <div class="saas-pill-title">Temporal Split</div>
        <div class="saas-pill-desc">Train 22–23 · Val 24 · Test 25</div>
      </div>
    </div>
    <div class="saas-pill">
      <div class="saas-pill-icon saas-pill-icon--amber">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>
      </div>
      <div>
        <div class="saas-pill-title">Đơn vị LapTimeSec</div>
        <div class="saas-pill-desc">Loại pit &amp; SC/VSC theo F1-03</div>
      </div>
    </div>
  </div>
</section>
"""


def register_saas_altair_theme() -> None:
    def _theme():
        return {
            "config": {
                "background": "transparent",
                "view": {"strokeWidth": 0},
                "font": SAAS_FONT,
                "title": {
                    "font": SAAS_FONT,
                    "fontSize": 14,
                    "fontWeight": 600,
                    "color": "#0F172A",
                    "anchor": "start",
                    "offset": 12,
                },
                "axis": {
                    "labelFont": SAAS_FONT,
                    "titleFont": SAAS_FONT,
                    "labelFontSize": 12,
                    "titleFontSize": 12,
                    "titleFontWeight": 600,
                    "labelColor": "#475569",
                    "titleColor": "#0F172A",
                    "gridColor": "rgba(15, 23, 42, 0.08)",
                    "gridDash": [3, 3],
                    "domainColor": "rgba(15, 23, 42, 0.22)",
                    "tickColor": "rgba(15, 23, 42, 0.22)",
                    "titlePadding": 10,
                },
                "legend": {
                    "labelFont": SAAS_FONT,
                    "titleFont": SAAS_FONT,
                    "labelFontSize": 12,
                    "titleFontSize": 12,
                    "titleFontWeight": 600,
                    "labelColor": "#334155",
                    "titleColor": "#0F172A",
                    "symbolStrokeWidth": 3,
                },
            }
        }

    alt.themes.register("saas_glass", _theme)
    alt.themes.enable("saas_glass")


def prepared_laps(root: Path) -> pd.DataFrame:
    frame, _ = load_prepared_data(root)
    return frame.loc[frame["split"].isin(["validation", "test"])]


def published_laps(root: Path, winner: ModelRunSpec, _frame: pd.DataFrame):
    return load_final_test_release(root, winner, _frame)


def editor_options(root: Path):
    return load_form_options(root)


def model_specs(root: Path, season: int):
    errors = {}
    specs = load_model_specs(root, models=["M4"] if season == 2025 else None, errors=errors)
    return specs, errors


def verified_model(root: Path, artifacts: Path, spec: ModelRunSpec, modified: int | None):
    return load_verified_pipelines(root, artifacts_root=artifacts, specs=[spec])[0]


def artifact_modified(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def number(value: float, digits: int = 3, *, signed: bool = False) -> str:
    formatted = f"{value:{'+' if signed else ''},.{digits}f}"
    return formatted.translate(str.maketrans(",.", ".,"))


def seconds(value: float) -> str:
    return f"{number(value)} s"


def difference(predicted: float, actual: float) -> str:
    delta = predicted - actual
    if delta == 0:
        return "0,000 s · Khớp thực tế"
    digits = 3
    if abs(delta) < 0.0005:
        return f"{delta:+.2e} s · {'Nhanh hơn' if delta < 0 else 'Chậm hơn'}"
    return f"{number(delta, digits, signed=True)} s · {'Nhanh hơn' if delta < 0 else 'Chậm hơn'}"


def sorted_choices(frame: pd.DataFrame, column: str) -> list:
    return sorted(frame[column].dropna().unique().tolist())


def clear_result() -> None:
    st.session_state.answer = False
    st.session_state.predictions = []
    st.session_state.trend = None


def edit_lap() -> None:
    st.session_state.hypothetical = True
    clear_result()


def set_lap(values: dict, *, hypothetical: bool = False) -> None:
    for field, value in values.items():
        st.session_state[f"input_{field}"] = value
    st.session_state.hypothetical = hypothetical
    clear_result()


def open_2024() -> None:
    st.session_state.season = 2024


def lookup_lap(laps: pd.DataFrame, season: int) -> pd.Series | None:
    if laps.empty:
        st.session_state.active_season = None
        return None
    preferred = FINAL_TEST_SAMPLE_ROW_ID if season == 2025 else VALIDATION_SAMPLE_ROW_ID
    initial = laps.loc[preferred] if preferred in laps.index else laps.iloc[0]
    if st.session_state.get("active_season") != season:
        st.session_state.lookup_event = initial["EventName"]
        st.session_state.lookup_driver = initial["Driver"]
        st.session_state.lookup_lap = initial["LapNumber"]
        st.session_state.active_season = season
    st.subheader("Tra vòng thật")
    event_col, driver_col, lap_col = st.columns([2, 1, 1])
    events = sorted_choices(laps, "EventName")
    if st.session_state.lookup_event not in events:
        st.session_state.lookup_event = initial["EventName"]
    event = event_col.selectbox(
        "Chặng",
        events,
        key="lookup_event",
        index=None,
    )
    event_laps = laps.loc[laps["EventName"].eq(event)]
    drivers = sorted_choices(event_laps, "Driver")
    if st.session_state.lookup_driver not in drivers:
        st.session_state.lookup_driver = drivers[0]
    driver = driver_col.selectbox(
        "Tay đua",
        drivers,
        key="lookup_driver",
        index=None,
    )
    driver_laps = event_laps.loc[event_laps["Driver"].eq(driver)]
    lap_numbers = sorted_choices(driver_laps, "LapNumber")
    if st.session_state.lookup_lap not in lap_numbers:
        st.session_state.lookup_lap = lap_numbers[0]
    lap_number = lap_col.selectbox(
        "Vòng",
        lap_numbers,
        key="lookup_lap",
        index=None,
        format_func=lambda value: str(int(value)),
    )
    return driver_laps.loc[driver_laps["LapNumber"].eq(lap_number)].iloc[0]


def render_final_lap(lap: pd.Series, winner: ModelRunSpec) -> None:
    st.subheader(f"{lap['EventName']} · {lap['Driver']} · Vòng {int(lap['LapNumber'])}")
    left, right = st.columns(2)
    left.metric(f"Dự đoán đã lưu · {winner.model} thắng F1-06", seconds(lap["y_pred"]))
    if left.button("Xem đáp án", key="reveal"):
        st.session_state.answer = True
    if st.session_state.answer:
        actual = lap["LapTimeSec"]
        right.metric("Thời gian thực tế", seconds(actual))
        right.caption(f"Sai số (dự đoán − thực tế) · {difference(lap['y_pred'], actual)}")


def render_final_metrics(metrics: FinalTestMetrics) -> None:
    st.subheader("Toàn bộ tập test 2025")
    mae, laps, within = st.columns(3)
    mae.metric("MAE", f"{number(metrics.mae_s, 6)} s")
    laps.metric("Số vòng sau lọc", number(metrics.n_laps, 0))
    within.metric("Sai số tuyệt đối ≤ 2 s", f"{number(metrics.within_2s_percent, 5)}%")
    within.caption(f"{number(metrics.within_2s_count, 0)} vòng trong ngưỡng")
    st.caption("Nguồn số liệu: lần đánh giá cuối đã công bố trong F1-06.")


def render_editor(
    options: dict,
    hypothetical: bool,
    train_categories: dict | None = None,
    context: dict | None = None,
):
    st.subheader("Vòng giả định" if hypothetical else "Đầu vào của vòng thật")
    values = {}
    slots = {}
    for index, (field, label, category) in enumerate(FIELDS):
        if index % 2 == 0:
            cols = st.columns(2)
        col = cols[index % 2]
        key = f"input_{field}"
        if category:
            available = sorted((set(options[category]) | {st.session_state[key]}) - {None})
            value = col.selectbox(
                label,
                available,
                key=key,
                index=None,
                accept_new_options=True,
                placeholder="Chọn hoặc nhập giá trị",
                on_change=edit_lap,
            )
        elif field == "fresh_tyre":
            value = col.selectbox(
                label,
                [True, False],
                key=key,
                index=None,
                on_change=edit_lap,
                format_func=lambda fresh: "Lốp mới" if fresh else "Lốp đã qua sử dụng",
            )
        elif field == "prior_tyre_laps":
            value = col.text_input(
                label,
                key=key,
                value=None,
                on_change=edit_lap,
                placeholder="Chưa có dữ liệu",
                help="Số vòng bộ lốp đã chạy trước vòng này. Nhập 0 cho bộ lốp chưa chạy vòng nào.",
            )
        else:
            value = col.number_input(label, step=1, key=key, value=None, on_change=edit_lap)
        values[field] = value
        slots[field] = col.empty()
    values["prior_tyre_laps_raw"] = values.pop("prior_tyre_laps")
    validation = parse_and_validate_form_inputs(**values, train_categories=train_categories)
    for field, error in validation.errors.items():
        slots[field].error(error)
    for field, _, category in FIELDS:
        if not category:
            continue
        if any(
            c.field == category
            for r in st.session_state.get("predictions", [])
            for c in r.category_checks
        ):
            continue
        value = values[field]
        known = (train_categories or {}).get(category)
        if value and known is None:
            slots[field].warning(f"{category}: không đủ dữ liệu train để kiểm tra nhãn.")
        elif value and str(value) not in known:
            slots[field].warning(
                f"{category} '{value}': nhãn mới, chưa xuất hiện trong train 2022–2023. "
                "Cách encoder xử lý sẽ được kiểm tra theo từng model khi dự đoán."
            )
    if validation.ok and context is not None:
        predicted_checks = {
            d["split"]: d
            for r in st.session_state.get("predictions", [])
            for d in r.tyre_domain_checks
        }
        checks = list(predicted_checks.values())
        if not checks:
            for split in ("train", "validation"):
                checks.extend(
                    check_tyre_domain(
                        context["tyre_domains"],
                        values["event_name"],
                        values["compound"],
                        [validation.prior_tyre_laps],
                        split=split,
                    ).to_dict("records")
                )
        with slots["prior_tyre_laps"].container():
            domain_view(checks)
            st.caption(
                "Min/max không có nghĩa mọi tuổi ở giữa đã được quan sát. "
                "Để trống giữ imputation; có thể nhập tuổi ngoài miền để khảo sát."
            )
    # Render verified encoder checks beside the corresponding fields on subsequent reruns.
    for field, _, category in FIELDS:
        if category:
            checks = [
                c
                for r in st.session_state.get("predictions", [])
                for c in r.category_checks
                if c.field == category
            ]
            messages = category_messages(checks)
            if messages:
                with slots[field].container():
                    for _, message in messages:
                        st.warning(message)
    return validation


def render_model_warnings(results: list[ModelPredictionResult]) -> None:
    reasons = {
        "missing_artifact": "Thiếu file pipeline.",
        "hash_mismatch": "SHA-256 của pipeline khác bản bàn giao.",
        "load_error": "Không nạp được pipeline.",
        "predict_error": "Pipeline gặp lỗi khi dự đoán đầu vào này.",
    }
    for result in results:
        if result.y_pred_s is None:
            LOG.warning("%s: %s", result.spec.model, result.message)
            st.warning(f"{result.spec.model} · {reasons[result.status]}")
    if any(
        result.status in {"missing_artifact", "hash_mismatch", "load_error"} for result in results
    ):
        st.caption("Xem mục chạy demo trong README để khôi phục pipeline đúng run.")


def render_predictions(results: list[ModelPredictionResult], actual: float | None) -> None:
    render_model_warnings(results)
    st.subheader("Thời gian dự đoán")
    valid = [result for result in results if result.y_pred_s is not None]
    if not valid:
        st.info("Hãy kiểm tra pipeline và thử dự đoán lại.")
        return

    for col, result in zip(st.columns(len(valid)), valid, strict=True):
        model = result.spec
        label = f"{model.model} · Thắng F1-06" if model.is_winner else model.model
        col.metric(label, seconds(result.y_pred_s))
        if actual is not None:
            col.caption(f"Sai số (dự đoán − thực tế) · {difference(result.y_pred_s, actual)}")
    if len(results) > 1:
        frame = pd.DataFrame(
            {"model": [r.spec.model for r in valid], "seconds": [r.y_pred_s for r in valid]}
        )
        base = alt.Chart(frame, description="So sánh thời gian dự đoán giữa các mô hình").encode(
            x=alt.X("seconds:Q", title=PRED_TITLE, scale=alt.Scale(zero=False, padding=28)),
            y=alt.Y("model:N", title=None, sort=MODELS),
        )
        bars = base.mark_bar(height=14, cornerRadiusEnd=7, opacity=0.88).encode(
            color=alt.Color(
                "model:N", scale=alt.Scale(domain=MODELS, range=MODEL_COLORS), legend=None
            ),
            tooltip=[
                alt.Tooltip("model:N", title="Mô hình"),
                alt.Tooltip("seconds:Q", title=PRED_TITLE, format=".3f"),
            ],
        )
        labels = base.mark_text(
            align="left", baseline="middle", dx=8, fontSize=12, fontWeight=600, color="#0F172A"
        ).encode(text=alt.Text("seconds:Q", format=".3f"))
        st.altair_chart(
            (bars + labels).properties(height=195, title="So sánh nhanh giữa các mô hình (s)"),
            width="stretch",
        )


def prediction_age_chart(frame: pd.DataFrame) -> alt.LayerChart:
    available = [model for model in MODELS if model in frame]
    base = alt.Chart(frame).encode(x=alt.X("age:Q", title=AGE_TITLE, axis=alt.Axis(tickMinStep=1)))
    lines = (
        base.transform_fold(available, as_=["model", "seconds"])
        .mark_line(strokeWidth=2.5)
        .encode(
            y=alt.Y("seconds:Q", title=PRED_TITLE, scale=alt.Scale(zero=False)),
            color=alt.Color(
                "model:N",
                title="Mô hình",
                scale=alt.Scale(domain=MODELS, range=MODEL_COLORS),
                legend=alt.Legend(orient="top"),
            ),
            strokeDash=alt.StrokeDash(
                "model:N",
                scale=alt.Scale(domain=MODELS, range=[[1, 0], [6, 3], [2, 3], [8, 3, 2, 3]]),
                legend=None,
            ),
        )
    )
    tooltip = [
        alt.Tooltip("age:Q", title=AGE_TITLE, format="d"),
        *[alt.Tooltip(f"{model}:Q", title=f"{model} (s)", format=".3f") for model in available],
    ]
    hover = alt.selection_point(
        fields=["age"], nearest=True, on="pointerover", clear="pointerout", empty=False
    )
    rule = base.mark_rule(color="#64748B").encode(
        opacity=alt.condition(hover, alt.value(0.85), alt.value(0))
    )
    targets = base.mark_point(opacity=0).encode(tooltip=tooltip).add_params(hover)
    layers = lines + rule + targets
    checks = frame.attrs.get("tyre_domain_checks", {}).get("train", [])
    if checks:
        outside = pd.DataFrame(checks)
        # Mark portions outside the train min/max for this EventName × Compound.
        if outside.n_samples.max() > 0:
            lo, hi = outside.min_age.iloc[0], outside.max_age.iloc[0]
            bounds = [(frame.age.min(), lo), (hi, frame.age.max())]
            bands = pd.DataFrame(
                [
                    {"start": max(a, frame.age.min()), "end": min(b, frame.age.max())}
                    for a, b in bounds
                    if min(b, frame.age.max()) > max(a, frame.age.min())
                ]
            )
            if not bands.empty:
                shading = (
                    alt.Chart(bands)
                    .mark_rect(color="#64748B", opacity=0.12)
                    .encode(x="start:Q", x2="end:Q")
                )
                layers = shading + layers
            boundaries = (
                alt.Chart(pd.DataFrame({"age": [lo, hi]}))
                .mark_rule(strokeDash=[3, 3], color="#64748B")
                .encode(x="age:Q")
            )
            layers = boundaries + layers
    return layers.properties(
        height=320,
        title="Xu hướng thời gian dự đoán theo tuổi lốp (M1–M4)",
        description="Dự đoán M1–M4 khi chỉ thay tuổi lốp đầu vòng",
    )


def actual_age_chart(frame: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(frame, description="Trung vị thời gian vòng theo tuổi lốp đầu vòng quan sát được")
        .mark_area(
            line={"color": MODEL_COLORS[1], "strokeWidth": 2.8},
            point=alt.OverlayMarkDef(size=55, filled=True, color=MODEL_COLORS[1]),
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="rgba(5, 150, 105, 0.28)", offset=0),
                    alt.GradientStop(color="rgba(5, 150, 105, 0.02)", offset=1),
                ],
                x1=1,
                x2=1,
                y1=0,
                y2=1,
            ),
        )
        .encode(
            x=alt.X("age:Q", title=AGE_TITLE, axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("median_s:Q", title=MEDIAN_TITLE, scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("age:Q", title=AGE_TITLE, format="d"),
                alt.Tooltip("median_s:Q", title=MEDIAN_TITLE, format=".3f"),
                alt.Tooltip("n_laps:Q", title="Số vòng", format="d"),
            ],
        )
        .properties(height=320, title="Trung vị thời gian vòng thực tế theo tuổi lốp (2024)")
    )


def render_tyre_charts(laps: pd.DataFrame, event: str | None, compound: str | None) -> None:
    st.subheader("Tuổi lốp và thời gian vòng")
    mode = st.radio(
        "Nguồn biểu đồ",
        ["Dự đoán của mô hình", "Dữ liệu thực tế 2024"],
        horizontal=True,
        key="age_mode",
    )
    if mode == "Dự đoán của mô hình":
        if st.session_state.trend is None:
            st.info("Bấm Dự đoán để xem đường tuổi lốp cho đầu vào hiện tại.")
            return
        frame, failures = st.session_state.trend
        render_model_warnings(list(failures.values()))
        if len(frame.columns) == 1:
            return
        st.caption("Mỗi đường chỉ thay tuổi lốp đầu vòng. M1 chỉ dùng chặng và số thứ tự vòng.")
        checks = frame.attrs.get("tyre_domain_checks", {})
        for split, points in checks.items():
            if not points:
                continue
            point = points[0]
            label = "Train 2022–2023" if split == "train" else "Tham chiếu validation 2024"
            if point["n_samples"]:
                st.caption(
                    f"{label} · {point['EventName']} × {point['Compound']}: "
                    f"{point['min_age']:g}–{point['max_age']:g} vòng; n={point['n_samples']}."
                )
            else:
                st.warning(
                    f"{label}: không đủ dữ liệu để kiểm tra miền tuổi lốp; "
                    "chưa xác định được phần ngoại suy."
                )
        st.caption(
            "Vùng nền xám ngoài hai đường biên nét đứt: ngoại suy ngoài miền train của cặp chặng × lốp. "
            "Validation chỉ là tham chiếu riêng; min/max không bảo đảm mọi tuổi giữa chúng đã xuất hiện."
        )
        st.altair_chart(prediction_age_chart(frame), width="stretch")
        columns = {"age": AGE_TITLE, **{model: f"{model} (s)" for model in MODELS}}
    else:
        if laps.empty:
            st.info("Chạy lệnh chuẩn bị F1-05 trong README để xem dữ liệu thực tế 2024.")
            return
        left, right = st.columns(2)
        events = sorted_choices(laps, "EventName")
        compounds = sorted_choices(laps, "Compound")
        event = left.selectbox(
            "Chặng trong dữ liệu 2024",
            events,
            index=events.index(event) if event in events else 0,
            key="observed_event",
        )
        compound = right.selectbox(
            "Loại lốp trong dữ liệu 2024",
            compounds,
            index=compounds.index(compound) if compound in compounds else 0,
            key="observed_compound",
        )
        frame = observed_tyre_trend(laps, event, compound)
        if frame.empty:
            st.info(
                "Không có vòng quan sát được tuổi lốp cho lựa chọn này. Hãy đổi chặng hoặc loại lốp."
            )
            return
        st.caption(
            "Các nhóm vòng có thể khác nhau về tay đua, đội và giai đoạn đua. Trung vị mô tả từng nhóm vòng."
        )
        st.altair_chart(actual_age_chart(frame), width="stretch")
        columns = {"age": AGE_TITLE, "median_s": MEDIAN_TITLE, "n_laps": "Số vòng"}
    with st.expander("Xem số liệu biểu đồ"):
        st.dataframe(frame.round(3).rename(columns=columns), hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(page_title="Dự đoán vòng đua F1", layout="wide")
    register_saas_altair_theme()
    st.html(CSS)
    st.html(HERO_HTML)
    season = st.radio(
        "Mùa giải",
        [2025, 2024],
        horizontal=True,
        key="season",
        format_func=lambda year: f"{year} · {'Final test' if year == 2025 else 'So sánh mô hình'}",
    )
    root = Path(os.environ.get("F1_APP_REPO_ROOT", ROOT))
    artifacts = Path(os.environ.get("F1_APP_ARTIFACTS_ROOT", root))
    specs, manifest_errors = model_specs(root, season)
    for model, error in manifest_errors.items():
        LOG.error("Cannot read %s manifest: %s", model, error)
        st.warning(f"{model} · Không đọc được metadata F1-06. Kiểm tra reports/models theo README.")
    winner = next((spec for spec in specs if spec.is_winner), None)
    if st.session_state.get("model_signature") != tuple(specs):
        clear_result()
        st.session_state.model_signature = tuple(specs)
    try:
        all_laps = prepared_laps(root)
    except (OSError, ValueError, KeyError):
        LOG.exception("Cannot read F1-05 prepared data")
        st.warning(
            "Chưa đọc được dữ liệu vòng thật. Chạy lệnh chuẩn bị dữ liệu F1-05 trong README."
        )
        all_laps = pd.DataFrame(columns=["Year", "row_id"])
    frame = all_laps.loc[all_laps["Year"].eq(season)]
    metrics = None
    if season == 2025:
        try:
            if winner is None:
                raise ValueError("Locked M4 metadata unavailable")
            frame, metrics = published_laps(root, winner, frame)
        except FileNotFoundError:
            LOG.exception("Missing published final-test file")
            st.warning("Kết quả final test 2025 đang chờ bàn giao. Bạn có thể xem mùa 2024.")
        except (OSError, ValueError, KeyError, TypeError):
            LOG.exception("Cannot verify the published F1-06 final test")
            st.warning(
                "Chưa xác minh được kết quả final test 2025. Hãy kiểm tra dữ liệu F1-05 và bộ kết quả F1-06."
            )
        if metrics is None:
            st.button("Sang mùa 2024", key="show_2024", on_click=open_2024)
            frame = frame.iloc[:0]
    else:
        frame = frame.set_index("row_id")
        if frame.empty:
            st.info("Chưa có vòng thật 2024 để tra cứu.")
    with st.container(border=True):
        lap = lookup_lap(frame, season)
        source = (season, None if lap is None else lap.name)
        if st.session_state.get("editor_source") != source:
            st.session_state.editor_source = source
            set_lap(
                VALIDATION_SAMPLE_FORM_DEFAULTS if lap is None else lap_form_values(lap),
                hypothetical=lap is None,
            )
        if lap is not None and st.session_state.hypothetical:
            if st.button("Khôi phục vòng thật đã chọn", key="restore_lap"):
                set_lap(lap_form_values(lap))
        real = lap is not None and not st.session_state.hypothetical
        if season == 2025:
            if real:
                render_final_lap(lap, winner)
            if metrics is not None:
                render_final_metrics(metrics)

    with st.container(border=True):
        context = editor_options(root)
        validation = render_editor(
            context["options"], st.session_state.hypothetical, context["train_categories"], context
        )
        if not real or season == 2024:
            if st.button("Dự đoán", key="predict", type="primary", disabled=not validation.ok):
                with st.spinner("Đang chạy pipeline…", show_time=True):
                    selected = (
                        tuple(specs) if season == 2024 else (() if winner is None else (winner,))
                    )
                    bundles = [
                        verified_model(
                            root, artifacts, spec, artifact_modified(artifacts / spec.artifact_path)
                        )
                        for spec in selected
                    ]
                    st.session_state.predictions = predict_all_models(
                        validation.row_dict, bundles, warning_context=context
                    )
                    if season == 2025:
                        st.rerun()
                    if season == 2024:
                        st.session_state.trend = predict_tyre_trend(
                            validation.row_dict,
                            bundles,
                            sweep_ages(validation.row_dict, context["tyre_domains"]),
                            warning_context=context,
                        )
                        st.rerun()

        actual = None
        if season == 2024 and real:
            if st.button("Xem đáp án", key="reveal"):
                st.session_state.answer = True
            if st.session_state.answer:
                actual = float(lap["LapTimeSec"])
                st.metric("Thời gian thực tế", seconds(actual))
        if st.session_state.predictions:
            render_predictions(st.session_state.predictions, actual)

    with st.container(border=True):
        if season == 2025:
            if metrics is not None and st.checkbox(
                "Phân tích final test 2025", key="final_analysis"
            ):
                final_view(frame)
        else:
            section = st.selectbox(
                "Khám phá validation 2024",
                [
                    "Tuổi lốp",
                    "So sánh M1–M4",
                    "Sai số theo chặng",
                    "Hệ số M4 và α",
                    "Hai tay đua",
                    "LapNumber × Compound",
                ],
                key="analysis_section",
            )
            if section == "Tuổi lốp":
                render_tyre_charts(
                    frame, st.session_state.input_event_name, st.session_state.input_compound
                )
            elif section == "So sánh M1–M4":
                comparison_view(root, specs)
            elif section == "Sai số theo chặng":
                event_view(root, specs)
            elif section == "Hệ số M4 và α":
                coefficient_view(root, specs)
            elif validation.ok:
                bundles = [
                    verified_model(
                        root, artifacts, spec, artifact_modified(artifacts / spec.artifact_path)
                    )
                    for spec in specs
                ]
                exploration_view(frame, validation.row_dict, bundles, context, section)
            else:
                st.info("Sửa các đầu vào chưa hợp lệ trước khi khảo sát.")


if __name__ == "__main__":
    main()
