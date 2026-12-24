
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.history import list_inspections


ROOT = Path(__file__).resolve().parents[1]

PCB_CLASSES = [
    "mouse_bite",
    "missing_copper",
    "scratch",
    "spurious_copper",
    "copper_burr",
    "stain",
    "short",
    "open",
]


def parse_counts(value):
    """Read defect counts stored in SQLite."""
    if isinstance(value, dict):
        return value

    try:
        return json.loads(value or "{}")
    except (TypeError, ValueError):
        return {}


def render_dashboard(limit: int = 500):
    """Render the PCB-IND overview dashboard."""

    st.markdown(
        '<div class="section-title">01 / SYSTEM OVERVIEW</div>',
        unsafe_allow_html=True,
    )



    records = list_inspections(limit=limit)

    if not records:
        st.info(
            "Chưa có dữ liệu kiểm tra. "
            "Hãy phân tích ảnh PCB để bắt đầu xây dựng Dashboard."
        )
        return

    # --------------------------------------------------------
    # DASHBOARD FILTERS
    # --------------------------------------------------------

    valid_records = []

    for record in records:
        try:
            record["_dashboard_date"] = datetime.fromisoformat(
                record["created_at"]
            ).date()
            valid_records.append(record)
        except (ValueError, TypeError, KeyError):
            continue

    if not valid_records:
        st.warning("Không có bản ghi với thời gian hợp lệ.")
        return

    models = sorted({
        record.get("model_name", "Unknown")
        for record in valid_records
    })

    available_dates = [
        record["_dashboard_date"]
        for record in valid_records
    ]

    min_date = min(available_dates)
    max_date = max(available_dates)

    st.markdown(
        '<div class="section-title">FILTER / DATA SELECTION</div>',
        unsafe_allow_html=True,
    )

    filter_col1, filter_col2, filter_col3 = st.columns(3)

    with filter_col1:
        start_date = st.date_input(
            "Từ ngày",
            value=min_date,
            min_value=min_date,
            max_value=max_date,
            key="dashboard_start_date",
        )

    with filter_col2:
        end_date = st.date_input(
            "Đến ngày",
            value=max_date,
            min_value=min_date,
            max_value=max_date,
            key="dashboard_end_date",
        )

    with filter_col3:
        model_filter = st.selectbox(
            "Mô hình AI",
            options=["Tất cả"] + models,
            key="dashboard_model_filter",
        )

    if start_date > end_date:
        st.warning("Ngày bắt đầu không thể lớn hơn ngày kết thúc.")
        return

    records = [
        record for record in valid_records
        if start_date <= record["_dashboard_date"] <= end_date
        and (
            model_filter == "Tất cả"
            or record.get("model_name", "Unknown") == model_filter
        )
    ]

    if not records:
        st.warning("Không có dữ liệu phù hợp với bộ lọc.")
        return

    st.caption(
        f"Đang hiển thị {len(records)} bản ghi "
        f"từ {start_date} đến {end_date} | "
        f"Model: {model_filter}"
    )


    # --------------------------------------------------------
    # AGGREGATE DATABASE DATA
    # --------------------------------------------------------

    total_inspections = len(records)

    total_defects = sum(
        int(record.get("total_detections", 0))
        for record in records
    )

    aggregate_counts = {
        name: 0 for name in PCB_CLASSES
    }

    for record in records:

        counts = parse_counts(
            record.get("counts_json")
        )

        for name, amount in counts.items():

            aggregate_counts[name] = (
                aggregate_counts.get(name, 0)
                + int(amount)
            )

    active_classes = sum(
        amount > 0
        for amount in aggregate_counts.values()
    )

    average_defects = (
        total_defects / total_inspections
        if total_inspections else 0
    )

    model_names = sorted({
        record.get("model_name", "Unknown")
        for record in records
    })

    # --------------------------------------------------------
    # TOP METRICS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">02 / INSPECTION METRICS</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "TOTAL INSPECTIONS",
        f"{total_inspections:,}",
    )

    c2.metric(
        "TOTAL DEFECTS",
        f"{total_defects:,}",
    )

    c3.metric(
        "ACTIVE DEFECT CLASSES",
        f"{active_classes}/8",
    )

    c4.metric(
        "AVG. DEFECTS / INSPECTION",
        f"{average_defects:.2f}",
    )

    st.caption(
        f"Dữ liệu trong {total_inspections} bản ghi gần nhất. "
        f"Model đã sử dụng: {', '.join(model_names)}."
    )

    # --------------------------------------------------------
    # DEFECT DISTRIBUTION
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">03 / DEFECT DISTRIBUTION</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)

    with left:

        st.markdown("**Thống kê 8 loại lỗi PCB**")

        defect_df = pd.DataFrame({
            "Số lượng": aggregate_counts
        })

        st.bar_chart(
            defect_df,
            height=330,
        )

    with right:

        st.markdown("**Tỷ trọng từng loại lỗi**")

        nonzero_counts = {
            name: amount
            for name, amount in aggregate_counts.items()
            if amount > 0
        }

        if nonzero_counts:

            distribution_df = pd.DataFrame({
                "Số lượng": nonzero_counts
            })

            st.bar_chart(
                distribution_df,
                height=330,
            )

            distribution_table = pd.DataFrame([
                {
                    "Loại lỗi": name,
                    "Số lượng": amount,
                    "Tỷ lệ (%)": round(
                        amount / total_defects * 100, 2
                    ) if total_defects else 0,
                }
                for name, amount in nonzero_counts.items()
            ])

            st.dataframe(
                distribution_table,
                use_container_width=True,
                hide_index=True,
            )

        else:
            st.info("Chưa ghi nhận lỗi nào.")

    # --------------------------------------------------------
    # INSPECTION TREND
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">04 / INSPECTION TREND</div>',
        unsafe_allow_html=True,
    )

    daily = {}

    for record in records:

        try:
            date_key = datetime.fromisoformat(
                record["created_at"]
            ).date().isoformat()

        except (ValueError, TypeError, KeyError):
            date_key = str(
                record.get("created_at", "")
            )[:10]

        if not date_key:
            continue

        if date_key not in daily:
            daily[date_key] = {
                "Lượt kiểm tra": 0,
                "Số lỗi": 0,
            }

        daily[date_key]["Lượt kiểm tra"] += 1

        daily[date_key]["Số lỗi"] += int(
            record.get("total_detections", 0)
        )

    if daily:

        trend_df = pd.DataFrame.from_dict(
            daily,
            orient="index",
        )

        trend_df.index.name = "Ngày"
        trend_df = trend_df.sort_index()

        trend_col1, trend_col2 = st.columns(2)

        with trend_col1:
            st.markdown("**Số lượt kiểm tra theo ngày**")
            st.line_chart(
                trend_df[["Lượt kiểm tra"]],
                height=260,
            )

        with trend_col2:
            st.markdown("**Số lỗi phát hiện theo ngày**")
            st.line_chart(
                trend_df[["Số lỗi"]],
                height=260,
            )

    # --------------------------------------------------------
    # RECENT INSPECTIONS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">05 / RECENT INSPECTIONS</div>',
        unsafe_allow_html=True,
    )

    recent_rows = []

    for record in records[:10]:

        recent_rows.append({
            "Thời gian": record.get("created_at", ""),
            "Tên ảnh": record.get("source_name", ""),
            "Model": record.get("model_name", ""),
            "Số lỗi": record.get("total_detections", 0),
            "Inspection ID": record.get("id", ""),
        })

    recent_df = pd.DataFrame(recent_rows)

    st.dataframe(
        recent_df,
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------
    # MODEL OVERVIEW
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">06 / MODEL OVERVIEW</div>',
        unsafe_allow_html=True,
    )

    model_summary = (
        pd.DataFrame([
            {
                "Model": name,
                "Số lượt sử dụng": sum(
                    1 for record in records
                    if record.get("model_name") == name
                ),
            }
            for name in model_names
        ])
    )

    st.dataframe(
        model_summary,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Dashboard tổng hợp dữ liệu lưu trong SQLite. "
        "Các chỉ số phản ánh lịch sử sử dụng ứng dụng, "
        "không phải Precision, Recall hoặc mAP của mô hình."
    )
