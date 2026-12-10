"""Focused analysis views; reports remain usable without pipeline binaries."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from f1_lap_time.demo_analysis import (
    alpha_reports,
    category_contrast,
    coefficient_tables,
    comparison_table,
    driver_pairs,
    event_comparison,
    event_table,
    filtered_final,
    lap_compound_sweep,
    predict_contrast,
)

MODELS = ["M1", "M2", "M3", "M4"]
COLORS = ["#2563EB", "#059669", "#D97706", "#E11D48"]
REPORT_ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError)


def model_color():
    return alt.Color("model:N", title="Mô hình", scale=alt.Scale(domain=MODELS, range=COLORS))


def table(frame):
    with st.expander("Bảng số liệu / nguồn chi tiết"):
        st.dataframe(frame, hide_index=True, width="stretch")


def unavailable(section, exc):
    st.warning(f"{section} · Không đọc/xác minh được báo cáo: {exc}. Các phần khác vẫn dùng được.")


def category_messages(checks):
    grouped = {}
    for c in checks:
        if c.status not in {"unseen", "insufficient_data"}:
            continue
        grouped.setdefault((c.field, c.value, c.status, c.handling), []).append(c.model)
    messages = []
    for (field, value, status, handling), models in grouped.items():
        names = ", ".join(sorted(set(models)))
        if status == "insufficient_data":
            detail = "không đủ dữ liệu để kiểm tra"
        else:
            detail = "nhãn mới, chưa gặp trong train"
            detail += {
                "all_zero": "; encoder đã xác minh handle_unknown='ignore': mã hóa toàn 0",
                "error": "; encoder từ chối nhãn mới",
            }.get(handling, "; chưa xác minh được cách encoder xử lý")
        messages.append((field, f"{names} sử dụng {field} · {value}: {detail}."))
    return messages


def checks_view(results):
    for _, message in category_messages([c for r in results for c in r.category_checks]):
        st.warning(message)
    unique = {tuple(sorted(d.items())) for r in results for d in r.tyre_domain_checks}
    domain_view([dict(d) for d in unique])


def domain_view(checks, target=None):
    target = target or st
    labels = {"train": "Train 2022–2023", "validation": "Tham chiếu validation 2024"}
    for d in checks:
        title = f"{labels[d['split']]} · {d['EventName']} × {d['Compound']}"
        interval = (
            f"{d['min_age']:g}–{d['max_age']:g} vòng; n={d['n_samples']}"
            if d["n_samples"]
            else "không có tuổi lốp quan sát được"
        )
        if d["status"] == "insufficient_data":
            target.warning(
                f"{title}: {interval}; không đủ dữ liệu để kiểm tra đầu vào (có thể đang để trống)."
            )
        elif d["status"] == "outside":
            target.warning(f"{title}: {interval}. Đầu vào ngoài miền — đang ngoại suy.")
        else:
            target.caption(f"{title}: {interval}. Đầu vào trong khoảng min/max.")


def comparison_view(root, specs):
    st.subheader("Mô hình nào có sai số validation thấp nhất?")
    try:
        frame, errors = comparison_table(root, specs)
        for model, error in errors.items():
            unavailable(model, error)
        if frame.empty:
            st.info("Không có báo cáo so sánh hợp lệ.")
            return
        display = frame[
            [
                "model",
                "algorithm",
                "features",
                "added",
                "split",
                "mae_s",
                "rmse_s",
                "mse_s2",
                "r2",
                "winner",
                "run_id",
            ]
        ].rename(
            columns={
                "algorithm": "Thuật toán",
                "features": "Nhóm biến",
                "added": "Biến thêm",
                "winner": "Thắng validation",
                "mae_s": "MAE (s)",
                "rmse_s": "RMSE (s)",
                "mse_s2": "MSE (s²)",
                "r2": "R²",
            }
        )
        st.dataframe(display, hide_index=True, width="stretch")
        metric = st.selectbox(
            "Metric so sánh",
            ["mae_s", "rmse_s", "mse_s2", "r2"],
            format_func=lambda m: {
                "mae_s": "MAE (s)",
                "rmse_s": "RMSE (s)",
                "mse_s2": "MSE (s²)",
                "r2": "R² (không đơn vị)",
            }[m],
        )
        split = st.radio("Tập so sánh", ["validation", "train"], horizontal=True)
        title = {"mae_s": "MAE (s)", "rmse_s": "RMSE (s)", "mse_s2": "MSE (s²)", "r2": "R²"}[metric]
        split_df = frame.loc[frame.split.eq(split)]
        base = alt.Chart(split_df).encode(
            x=alt.X(f"{metric}:Q", title=title, scale=alt.Scale(zero=False, padding=32)),
            y=alt.Y("model:N", title="Mô hình", sort=MODELS),
        )
        bars = base.mark_bar(height=18, cornerRadiusEnd=8, opacity=0.88).encode(
            color=model_color(),
            tooltip=[
                "model",
                "run_id",
                "split",
                "winner",
                *["mae_s", "rmse_s", "mse_s2", "r2"],
            ],
        )
        labels = base.mark_text(
            align="left", baseline="middle", dx=8, fontSize=12, fontWeight=600, color="#0F172A"
        ).encode(text=alt.Text(f"{metric}:Q", format=".4f"))
        st.altair_chart(
            (bars + labels).properties(height=220, title=f"So sánh {title} trên tập {split}"),
            width="stretch",
        )
        vals = frame.loc[frame.split.eq("validation")].set_index("model")
        if {"M3", "M4"}.issubset(vals.index):
            improvement = vals.loc["M3", "mae_s"] - vals.loc["M4", "mae_s"]
            st.write(
                f"M4 giảm MAE validation so với M3 {improvement:.6f} s. Đây là cải thiện nhỏ "
                "theo tiêu chí đã chốt; chưa có kiểm định ý nghĩa thống kê. "
                "M4 không được khẳng định tốt hơn ở mọi metric hoặc mọi chặng."
            )
        st.caption(
            "Nguồn: reports/models/comparison.csv, scores.csv và metadata đúng run đã khóa. "
            "Train 2022–2023; validation 2024. Final test 2025 nằm ở phần riêng, không dùng chọn model."
        )
    except REPORT_ERRORS as exc:
        unavailable("So sánh mô hình", exc)


def event_view(root, specs):
    st.subheader("Mô hình sai nhiều ở Grand Prix nào trong năm 2024?")
    if not specs:
        st.info("Chưa có metadata model hợp lệ.")
        return
    name = st.selectbox("Model theo chặng", [s.model for s in specs], index=len(specs) - 1)
    spec = next(s for s in specs if s.model == name)
    try:
        frame = event_table(root, spec)
        metric = st.radio(
            "Sai số theo chặng",
            ["mae_s", "mean_error_s"],
            horizontal=True,
            format_func=lambda m: "MAE (s)" if m == "mae_s" else "Sai số trung bình có dấu (s)",
        )
        base = alt.Chart(frame)
        if metric == "mean_error_s":
            point_color = alt.condition(
                alt.datum.mean_error_s < 0, alt.value("#059669"), alt.value("#E11D48")
            )
        else:
            point_color = alt.value(COLORS[MODELS.index(name)])
        stems = base.mark_rule(strokeWidth=2, opacity=0.45).encode(
            x=alt.value(0) if metric == "mae_s" else alt.XDatum(0),
            x2=f"{metric}:Q",
            y=alt.Y("EventName:N", title="Grand Prix", sort="-x"),
            color=point_color,
        )
        dots = base.mark_point(filled=True, size=95).encode(
            x=alt.X(
                f"{metric}:Q", title="MAE (s)" if metric == "mae_s" else "Dự đoán − thực tế (s)"
            ),
            y=alt.Y("EventName:N", title="Grand Prix", sort="-x"),
            color=point_color,
            shape=alt.Shape("train_status:N", title="Chặng trong train"),
            tooltip=["EventName", "mae_s", "mean_error_s", "n_laps", "train_status", "run_id"],
        )
        zero = (
            alt.Chart(pd.DataFrame({"zero": [0]}))
            .mark_rule(strokeDash=[4, 3], color="#64748B")
            .encode(x="zero:Q")
        )
        chart_title = (
            f"{name} · Sai số tuyệt đối trung bình (MAE) theo chặng"
            if metric == "mae_s"
            else f"{name} · Độ lệch trung bình có dấu (xanh: nhanh hơn, đỏ: chậm hơn)"
        )
        st.altair_chart(
            (zero + stems + dots).properties(height=580, title=chart_title), width="stretch"
        )
        table(frame)
        st.write(
            "error = dự đoán − thực tế: âm là dự đoán nhanh hơn; dương là chậm hơn. "
            "Nhãn hình dạng phân biệt chặng đã gặp/chưa gặp trong train 2022–2023."
        )
        st.caption(f"Nguồn: reports/models/{name}/{spec.run_id}/validation_by_event.csv")
    except REPORT_ERRORS as exc:
        unavailable(name, exc)
    by_name = {s.model: s for s in specs}
    if {"M3", "M4"}.issubset(by_name):
        try:
            contrast = event_comparison(root, by_name["M4"], by_name["M3"])
            st.subheader("M4 cải thiện hay giảm chất lượng so với M3 tại từng chặng?")
            delta_color = alt.condition(
                alt.datum.delta_mae_s < 0, alt.value("#059669"), alt.value("#E11D48")
            )
            base_c = alt.Chart(contrast)
            stems_c = base_c.mark_rule(strokeWidth=2.5, opacity=0.65).encode(
                x=alt.XDatum(0),
                x2="delta_mae_s:Q",
                y=alt.Y("group:N", title="Grand Prix", sort="x"),
                color=delta_color,
            )
            chart = base_c.mark_point(filled=True, size=90).encode(
                x=alt.X("delta_mae_s:Q", title="MAE M4 − MAE M3 (s); âm (xanh) là M4 tốt hơn"),
                y=alt.Y("group:N", title="Grand Prix", sort="x"),
                color=delta_color,
                tooltip=["group", "n_laps", "m3_mae_s", "m4_mae_s", "delta_mae_s"],
            )
            zero = (
                alt.Chart(pd.DataFrame({"zero": [0]}))
                .mark_rule(strokeDash=[4, 3], color="#64748B")
                .encode(x="zero:Q")
            )
            st.altair_chart(
                (zero + stems_c + chart).properties(
                    height=580, title="Chênh lệch MAE giữa M4 và M3 theo chặng"
                ),
                width="stretch",
            )
            table(contrast)
            st.caption('Nguồn: comparison_with_m3.csv của M4 đã khóa, chỉ scope="event".')
        except REPORT_ERRORS as exc:
            unavailable("Đối chiếu M3/M4 theo chặng", exc)


def final_view(frame):
    st.subheader("M4 lệch bao nhiêu trên các vòng final test 2025?")
    summary = frame.attrs.get("final_test_summary", {})
    if summary:
        st.caption("Báo cáo toàn tập M4 đã công bố; tách riêng khỏi lựa chọn model/α.")
        labels = {"mae_s": "MAE (s)", "rmse_s": "RMSE (s)", "mse_s2": "MSE (s²)", "r2": "R²"}
        columns = [c for c in ["model", "run_id", "n_laps", *labels] if c in summary]
        st.dataframe(
            pd.DataFrame([summary])[columns].rename(columns=labels),
            hide_index=True,
            width="stretch",
        )
    event = st.selectbox("Lọc chặng final test", ["Toàn bộ", *sorted(frame.EventName.unique())])
    selected, metrics = filtered_final(frame, None if event == "Toàn bộ" else event)
    if selected.empty:
        st.info("Bộ lọc không có vòng.")
        return
    cols = st.columns(3)
    cols[0].metric("Số vòng sau bộ lọc", metrics["n_laps"])
    cols[1].metric("Median |error| sau lọc (s)", f"{metrics['median_s']:.6f}")
    cols[2].metric("P90 |error| sau lọc (s)", f"{metrics['p90_s']:.6f}")
    st.caption(
        "Thống kê sau lọc tính trên toàn bộ vòng được chọn trước làm tròn. "
        "Các thống kê toàn tập ở phía trên giữ nguyên khi lọc."
    )
    drawn = selected.sample(n=min(len(selected), 3000), random_state=7).reset_index()
    st.caption(
        f"Phần vẽ dùng {len(drawn):,}/{len(selected):,} vòng, mẫu cố định seed=7 nếu vượt 3.000. "
        "Bảng sai số lớn dùng toàn bộ tập sau lọc. Nguồn: final_test_predictions.csv "
        "và final_test_summary.json đã xác minh, ghép dữ liệu F1-05 bằng row_id."
    )
    tooltip = [
        "row_id",
        "EventName",
        "Driver",
        "Team",
        "LapNumber",
        "LapTimeSec",
        "y_pred",
        "residual_s",
    ]
    low = float(selected[["LapTimeSec", "y_pred"]].min().min())
    high = float(selected[["LapTimeSec", "y_pred"]].max().max())
    margin = max(1.0, (high - low) * 0.03)
    extent = [low - margin, high + margin]
    scale = alt.Scale(domain=extent, zero=False)
    scatter = (
        alt.Chart(drawn)
        .mark_circle(size=32, opacity=0.72, color=COLORS[0])
        .encode(
            x=alt.X("LapTimeSec:Q", title="Thực tế (s)", scale=scale),
            y=alt.Y("y_pred:Q", title="Dự đoán M4 (s)", scale=scale),
            tooltip=tooltip,
        )
    )
    identity = (
        alt.Chart(pd.DataFrame({"actual": extent, "pred": extent}))
        .mark_line(strokeDash=[5, 3], strokeWidth=2, color=COLORS[1])
        .encode(x="actual:Q", y="pred:Q")
    )
    st.altair_chart(
        (scatter + identity).properties(
            height=440, title="Dự đoán M4 so với thực tế · nét đứt y=x"
        ),
        width="stretch",
    )
    residual = (
        alt.Chart(drawn)
        .mark_circle(size=32, opacity=0.72)
        .encode(
            x=alt.X("LapTimeSec:Q", title="Thực tế (s)", scale=alt.Scale(zero=False)),
            y=alt.Y("residual_s:Q", title="Residual = dự đoán − thực tế (s)"),
            color=alt.condition(
                alt.datum.residual_s <= 0, alt.value("#059669"), alt.value("#E11D48")
            ),
            tooltip=tooltip,
        )
    )
    zero = (
        alt.Chart(pd.DataFrame({"zero": [0]}))
        .mark_rule(strokeDash=[5, 3], color="#64748B")
        .encode(y="zero:Q")
    )
    st.altair_chart(
        (residual + zero).properties(
            height=320, title="Phân bố sai số (xanh: dự đoán nhanh hơn, đỏ: chậm hơn)"
        ),
        width="stretch",
    )
    st.caption("Residual âm: dự đoán nhanh hơn; dương: dự đoán chậm hơn.")
    st.write("Các vòng có sai số tuyệt đối lớn nhất sau lọc")
    st.dataframe(
        selected.sort_values("absolute_error_s", ascending=False)
        .head(50)
        .reset_index()[
            [
                "EventName",
                "Driver",
                "LapNumber",
                "absolute_error_s",
                "residual_s",
                "LapTimeSec",
                "y_pred",
                "Team",
                "Compound",
                "row_id",
            ]
        ],
        hide_index=True,
        width="stretch",
    )
    table(selected.reset_index())


def coefficient_view(root, specs):
    st.subheader("M4 thay đổi bao nhiêu giây khi đổi một biến?")
    spec = next((s for s in specs if s.model == "M4"), None)
    if spec is None:
        st.info("Metadata M4 chưa sẵn sàng; các model khác vẫn dùng được.")
        return
    try:
        numeric, categorical = coefficient_tables(root, spec)
        st.caption(
            "Nguồn: coefficients.csv và scaler_statistics.csv của run M4 đã khóa. "
            "train_m4 export ridge.coef_ theo đầu vào chuẩn hóa; train_std là scaler.scale_. "
            "Quy đổi giây/đơn vị = coefficient_s / train_std đúng một lần."
        )
        st.dataframe(
            numeric[["feature", "coefficient_s", "train_std", "seconds_per_unit"]],
            hide_index=True,
            width="stretch",
        )
        st.write(
            "seconds_per_unit: số giây dự đoán thay đổi khi tăng một đơn vị và giữ đầu vào khác "
            "cố định. FreshTyre: False → True; TyreLife_start: thêm một vòng tuổi lốp đầu vòng."
        )
        base_coef = alt.Chart(numeric).encode(
            x=alt.X("seconds_per_unit:Q", title="Thay đổi thời gian (s / đơn vị)"),
            y=alt.Y("feature:N", title="Biến", sort="-x"),
        )
        bars_coef = base_coef.mark_bar(height=20, cornerRadius=6, opacity=0.9).encode(
            color=alt.condition(
                alt.datum.seconds_per_unit < 0, alt.value("#059669"), alt.value("#E11D48")
            ),
            tooltip=["feature", "coefficient_s", "train_std", "seconds_per_unit"],
        )
        zero_coef = (
            alt.Chart(pd.DataFrame({"zero": [0]}))
            .mark_rule(strokeDash=[3, 3], color="#64748B")
            .encode(x="zero:Q")
        )
        st.altair_chart(
            (zero_coef + bars_coef).properties(
                height=210, title="Mức thay đổi thời gian vòng trên mỗi đơn vị biến"
            ),
            width="stretch",
        )
        field = st.selectbox("Biến phân loại", sorted(categorical.field.unique()))
        labels = sorted(categorical.loc[categorical.field.eq(field), "label"])
        if len(labels) >= 2:
            a = st.selectbox("Nhãn A", labels, key="coef_a")
            b = st.selectbox("Nhãn B", labels, index=1, key="coef_b")
            st.write(
                f"Chuyển {field}: {a} → {b}, chênh lệch B − A = "
                f"{category_contrast(categorical, field, a, b):+.6f} s; giữ biến khác cố định."
            )
        table(categorical)
        st.info(
            "Đây là quan hệ trong mô hình, không phải kết luận nhân quả. "
            "Không diễn giải hệ số one-hot riêng lẻ thành tác động tuyệt đối."
        )
    except REPORT_ERRORS as exc:
        unavailable("Hệ số M4", exc)
    try:
        sweep, summary = alpha_reports(root, spec)
        st.subheader("Vì sao chọn α = 10 trên validation 2024?")
        base_alpha = alt.Chart(sweep).encode(
            x=alt.X("alpha:Q", title="α (trục log)", scale=alt.Scale(type="log")),
            y=alt.Y("val_mae_s:Q", title="MAE validation 2024 (s)", scale=alt.Scale(zero=False)),
            tooltip=["alpha", "val_mae_s", "run_id", "selected"],
        )
        chart = base_alpha.mark_line(point=True, strokeWidth=2.5, color=COLORS[0])
        chosen = (
            alt.Chart(sweep.loc[sweep.selected])
            .mark_point(shape="diamond", size=240, filled=True, color=COLORS[-1])
            .encode(x="alpha:Q", y="val_mae_s:Q", tooltip=["alpha", "val_mae_s", "run_id"])
        )
        st.altair_chart(
            (chart + chosen).properties(height=280, title="Độ nhạy MAE theo tham số Ridge α"),
            width="stretch",
        )
        st.write(
            f"α={summary['selected_alpha']:g} được chọn từ sweep chính thức theo MAE validation chưa làm tròn; "
            f"ngưỡng hòa {summary['tie_breaking_threshold_seconds']:g} s. "
            "Nếu hòa MAE, xét RMSE, rồi ưu tiên α lớn hơn khi vẫn hòa. "
            "Dấu hình thoi là run đã chọn. Không dùng test 2025 để chọn α."
        )
        st.caption(summary["selection_reason"])
        table(sweep)
    except REPORT_ERRORS as exc:
        unavailable("Độ nhạy α", exc)


def exploration_view(laps, row, bundles, context, kind):
    if laps.empty:
        st.info("Cần dữ liệu validation 2024 đã xác minh để khảo sát.")
        return
    if kind == "Hai tay đua":
        event = st.selectbox("Chặng so sánh hai tay đua", sorted(laps.EventName.unique()))
        pairs = driver_pairs(laps, event)
        if len({p[0] for p in pairs}) < 2:
            st.info("Chặng này cần ít nhất hai tay đua có dữ liệu.")
            return
        # Choose teammates by default, preserving an explicit Driver–Team key for ambiguity.
        default = next(
            (p for p in pairs if any(q[1] == p[1] and q[0] != p[0] for q in pairs)), pairs[0]
        )
        a = st.selectbox(
            "Tay đua–đội A", pairs, index=pairs.index(default), format_func=lambda p: " · ".join(p)
        )
        others = [p for p in pairs if p[0] != a[0]]
        teammate = next((p for p in others if p[1] == a[1]), others[0])
        b = st.selectbox(
            "Tay đua–đội B",
            others,
            index=others.index(teammate),
            format_func=lambda p: " · ".join(p),
        )
        st.caption(
            "Chỉ liệt kê cặp Driver–Team có thật tại chặng 2024; giữ chung số vòng, loại lốp, "
            "tuổi lốp, FreshTyre và Stint từ form. "
            + (
                "Hai đồng đội: chỉ Driver thay đổi; M1/M2 phải gần 0."
                if a[1] == b[1]
                else "Khác đội: so sánh hai cặp tay đua–đội."
            )
        )
        if st.button("So sánh hai tay đua", disabled=not bundles):
            data, failures, checks = predict_contrast(
                {**row, "EventName": event},
                bundles,
                {"Driver": a[0], "Team": a[1]},
                {"Driver": b[0], "Team": b[1]},
                context,
            )
            show_failures(failures)
            checks_view(checks)
            if not data.empty:
                base_pair = alt.Chart(data).encode(
                    x=alt.X("delta_s:Q", title="Dự đoán B − A (s)"),
                    y=alt.Y("model:N", title="Mô hình", sort=MODELS),
                )
                stems_pair = base_pair.mark_rule(strokeWidth=3, opacity=0.7).encode(
                    x=alt.XDatum(0),
                    x2="delta_s:Q",
                    color=model_color(),
                )
                chart = base_pair.mark_point(filled=True, size=140).encode(
                    color=model_color(),
                    tooltip=["model", "prediction_A_s", "prediction_B_s", "delta_s"],
                )
                zero = (
                    alt.Chart(pd.DataFrame({"zero": [0]}))
                    .mark_rule(strokeDash=[4, 3], color="#64748B")
                    .encode(x="zero:Q")
                )
                st.altair_chart(
                    (zero + stems_pair + chart).properties(
                        height=220, title="Chênh lệch dự đoán giữa hai tay đua (B − A)"
                    ),
                    width="stretch",
                )
                table(data)
        st.info(
            "So sánh có điều kiện trong mô hình; không phải tác động nhân quả hoặc xếp hạng năng lực tay đua."
        )
    else:
        event = row["EventName"]
        subset = laps.loc[laps.EventName.eq(event)]
        compounds = sorted(subset.Compound.dropna().unique())
        if len(compounds) < 2:
            st.info("Chặng đang chọn không có đủ hai Compound thật trong validation 2024.")
            return
        if not bundles:
            st.info("Không có metadata/pipeline để khảo sát.")
            return
        name = st.selectbox("Model LapNumber × Compound", [b.spec.model for b in bundles])
        a = st.selectbox("Compound A", compounds)
        b = st.selectbox("Compound B", [c for c in compounds if c != a])
        st.caption(
            f"{event}: giữ nguyên EventName, Driver, Team, tuổi lốp, FreshTyre và Stint từ form. "
            "Giả định tuổi lốp không đổi tại mọi LapNumber. Miền số vòng lấy từ chặng validation 2024."
        )
        st.write(
            "M1: hai đường trùng vì không dùng Compound. M2–M4: khoảng cách cố định theo "
            "LapNumber vì mô hình cộng riêng các ảnh hưởng, không có interaction tương ứng."
        )
        if st.button("Vẽ hai đường theo LapNumber"):
            numbers = pd.to_numeric(subset.LapNumber, errors="raise")
            numbers = numbers.loc[numbers.ge(1) & numbers.mod(1).eq(0)]
            if numbers.empty:
                st.info("Không có số vòng nguyên hợp lệ.")
                return
            data, failures, checks = lap_compound_sweep(
                row,
                [v for v in bundles if v.spec.model == name],
                (a, b),
                list(range(int(numbers.min()), int(numbers.max()) + 1)),
                context,
            )
            show_failures(failures)
            checks_view(checks)
            if not data.empty:
                long = data.melt(
                    id_vars=["LapNumber", "delta_s", "prediction_A_s", "prediction_B_s"],
                    value_vars=["prediction_A_s", "prediction_B_s"],
                    var_name="compound",
                    value_name="seconds",
                )
                long["compound"] = long.compound.map({"prediction_A_s": a, "prediction_B_s": b})
                chart = (
                    alt.Chart(long)
                    .mark_line(strokeWidth=2.6)
                    .encode(
                        x=alt.X(
                            "LapNumber:Q", title="Số thứ tự vòng", axis=alt.Axis(tickMinStep=1)
                        ),
                        y=alt.Y(
                            "seconds:Q", title="Thời gian dự đoán (s)", scale=alt.Scale(zero=False)
                        ),
                        strokeDash=alt.StrokeDash("compound:N", title="Compound"),
                        color=alt.Color(
                            "compound:N",
                            title="Compound",
                            scale=alt.Scale(domain=[a, b], range=[COLORS[0], COLORS[2]]),
                        ),
                    )
                )
                hover = (
                    alt.Chart(data)
                    .mark_point(opacity=0, size=180)
                    .encode(
                        x="LapNumber:Q",
                        y="prediction_A_s:Q",
                        tooltip=["LapNumber", "prediction_A_s", "prediction_B_s", "delta_s"],
                    )
                )
                nearest = alt.selection_point(
                    fields=["LapNumber"],
                    nearest=True,
                    on="pointerover",
                    clear="pointerout",
                    empty=False,
                )
                hover = hover.add_params(nearest)
                rule = (
                    alt.Chart(data)
                    .mark_rule(strokeDash=[3, 3])
                    .encode(
                        x="LapNumber:Q",
                        opacity=alt.condition(nearest, alt.value(0.7), alt.value(0)),
                    )
                )
                st.altair_chart(chart + rule + hover, width="stretch")
                st.caption(f"A = {a}; B = {b}; delta = B − A (s).")
                table(data)


def show_failures(failures):
    for name, message in sorted({(r.spec.model, r.message) for r in failures}):
        st.warning(f"{name} bị loại khỏi phép so sánh: {message}")
