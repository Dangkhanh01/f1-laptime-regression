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
MODEL_COLORS = ["#5f6f86", "#287b66", "#88549f", "#b34932"]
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
CSS = """
<style>
.stMainBlockContainer { max-width: 74rem; padding-top: 3rem; }
[data-testid="stAppDeployButton"] { display: none; }
[data-testid="stButton"] button, [data-testid="stSelectbox"] [role="combobox"] {
    min-height: 44px;
}
[data-testid="stCaptionContainer"] p { color: inherit; }
[data-testid="stMetricLabel"] p { white-space: normal; }
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
[data-testid="stMetricValue"] > div { font-size: clamp(1.25rem, 3vw, 2rem); }
button:focus-visible, a:focus-visible, input:focus-visible,
[role="combobox"]:focus-visible, summary:focus-visible {
    outline: 2px solid #2563eb;
    outline-offset: 2px;
}
.stMainBlockContainer :is(button, input, summary, h1, h2, h3) { scroll-margin: 4rem; }
[data-testid="stVegaLiteChart"] :is(.role-axis-label, .role-axis-title, .role-legend-label, .role-legend-title) text {
    fill: currentColor;
}
@media (max-width: 40rem) {
    .stMainBlockContainer { padding-inline: 1rem; }
    [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { flex: 1 1 100%; }
}
</style>
"""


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
        chart = (
            alt.Chart(frame, description="So sánh thời gian dự đoán giữa các mô hình")
            .mark_circle(size=120, opacity=1)
            .encode(
                x=alt.X("seconds:Q", title=PRED_TITLE, scale=alt.Scale(zero=False, padding=20)),
                y=alt.Y("model:N", title=None, sort=MODELS),
                color=alt.Color(
                    "model:N", scale=alt.Scale(domain=MODELS, range=MODEL_COLORS), legend=None
                ),
                tooltip=[
                    alt.Tooltip("model:N", title="Mô hình"),
                    alt.Tooltip("seconds:Q", title=PRED_TITLE, format=".3f"),
                ],
            )
            .properties(height=190)
        )
        st.altair_chart(chart, width="stretch")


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
    rule = base.mark_rule(color="#596271").encode(
        opacity=alt.condition(hover, alt.value(0.8), alt.value(0))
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
                    .mark_rect(color="#808080", opacity=0.18)
                    .encode(x="start:Q", x2="end:Q")
                )
                layers = shading + layers
            boundaries = (
                alt.Chart(pd.DataFrame({"age": [lo, hi]}))
                .mark_rule(strokeDash=[3, 3])
                .encode(x="age:Q")
            )
            layers = boundaries + layers
    return layers.properties(height=300, description="Dự đoán M1–M4 khi chỉ thay tuổi lốp đầu vòng")


def actual_age_chart(frame: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(frame, description="Trung vị thời gian vòng theo tuổi lốp đầu vòng quan sát được")
        .mark_line(
            point=alt.OverlayMarkDef(size=45, filled=True, color=MODEL_COLORS[1]),
            color=MODEL_COLORS[1],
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
        .properties(height=300)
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
    st.html(CSS)
    st.title("Dự đoán vòng đua F1")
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

    st.divider()
    context = editor_options(root)
    validation = render_editor(
        context["options"], st.session_state.hypothetical, context["train_categories"], context
    )
    if not real or season == 2024:
        if st.button("Dự đoán", key="predict", type="primary", disabled=not validation.ok):
            with st.spinner("Đang chạy pipeline…", show_time=True):
                selected = tuple(specs) if season == 2024 else (() if winner is None else (winner,))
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

    st.divider()
    if season == 2025:
        if metrics is not None and st.checkbox("Phân tích final test 2025", key="final_analysis"):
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
