
from __future__ import annotations

import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pdf_report import create_inspection_pdf, create_batch_pdf
from src.dashboard import render_dashboard
from src.model_comparison import render_model_comparison
from src.history import (
    initialize_database,
    save_inspection,
    list_inspections,
    get_inspection,
)

WEIGHTS = (
    ROOT / "results" / "yolo26"
    / "pcb_yolo26n_100e" / "weights" / "best.pt"
)
CLASSES_FILE = ROOT / "classes.json"

st.set_page_config(
    page_title="PCB-IND Inspector",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

initialize_database()


# ============================================================
# STYLE
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background: #0b0d12;
        color: #edf0f5;
    }

    section[data-testid="stSidebar"] {
        background: #11151d;
        border-right: 1px solid #292f3a;
    }

    .main-title {
        font-size: 34px;
        font-weight: 850;
        color: #ffffff;
        letter-spacing: 1px;
    }

    .accent { color: #ef4444; }

    .subtitle {
        color: #929baa;
        font-size: 13px;
        margin-bottom: 15px;
    }

    .section-title {
        font-size: 18px;
        font-weight: 750;
        border-left: 3px solid #ef4444;
        padding-left: 10px;
        margin: 18px 0;
    }

    div[data-testid="stMetric"] {
        background: #151a23;
        border: 1px solid #2a303b;
        border-radius: 10px;
        padding: 13px;
    }

    div.stButton > button[kind="primary"] {
        background: #e53946;
        border: 1px solid #e53946;
        color: white;
        font-weight: 750;
        border-radius: 8px;
        min-height: 44px;
    }

    .footer {
        color: #77808f;
        border-top: 1px solid #292f3a;
        padding-top: 15px;
        margin-top: 35px;
        font-size: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MODEL
# ============================================================

@st.cache_resource(show_spinner=False)
def load_detector(device: str):

    from src.inference import PCBDetector

    return PCBDetector(
        weights=WEIGHTS,
        classes_file=CLASSES_FILE,
        device=device,
    )


def run_prediction(
    image_bytes: bytes,
    file_name: str,
    detector,
    confidence: float,
    iou: float,
    image_size: int,
):

    image = Image.open(
        BytesIO(image_bytes)
    ).convert("RGB")

    result = detector.predict(
        image=image,
        conf=confidence,
        iou=iou,
        imgsz=image_size,
    )

    saved = save_inspection(
        source_name=file_name,
        result=result,
        model_name="YOLO26n",
        original_image=image,
    )

    return image, result, saved


# ============================================================
# HELPERS
# ============================================================

def make_detection_table(detections):

    rows = []

    for index, item in enumerate(detections, start=1):

        x1, y1, x2, y2 = item["bbox"]

        rows.append({
            "STT": index,
            "Loại lỗi": item["class_name"],
            "Confidence (%)": round(
                item["confidence"] * 100, 2
            ),
            "X1": x1,
            "Y1": y1,
            "X2": x2,
            "Y2": y2,
        })

    return pd.DataFrame(
        rows,
        columns=[
            "STT", "Loại lỗi", "Confidence (%)",
            "X1", "Y1", "X2", "Y2",
        ],
    )


def show_summary(summary):

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "TOTAL DEFECTS",
        summary["total_detections"],
    )

    c2.metric(
        "DEFECT TYPES",
        sum(v > 0 for v in summary["counts"].values()),
    )

    c3.metric(
        "IMAGE RESOLUTION",
        f'{summary["image_width"]} × {summary["image_height"]}',
    )


def show_statistics(counts):

    frame = pd.DataFrame({
        "Số lượng": counts
    })

    st.bar_chart(frame, height=300)


def json_download(data):

    return json.dumps(
        data,
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="font-size:25px;font-weight:850;color:white;">
            PCB<span style="color:#ef4444;">-IND</span>
        </div>
        <div style="font-size:11px;color:#929baa;letter-spacing:2px;">
            INTELLIGENT PCB INSPECTION
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("### ⚙️ Detection Settings")

    confidence = st.slider(
        "Confidence threshold",
        0.05, 0.95, 0.25, 0.05,
    )

    iou = st.slider(
        "IoU threshold",
        0.10, 0.90, 0.45, 0.05,
    )

    image_size = st.selectbox(
        "Image size",
        [640, 800, 1024],
        index=0,
    )

    st.divider()

    st.markdown("### 🖥️ Processing Device")

    device_choice = st.radio(
        "Thiết bị",
        [
            "CPU",
            "GPU CUDA",
        ],
        index=0,
        help="Đang ưu tiên CPU để không ảnh hưởng D-FINE.",
    )

    device = "cpu" if device_choice == "CPU" else "0"

    st.divider()

    st.markdown("### 📦 Model Information")

    st.write("Model: YOLO26n")
    st.write("Classes: 8")

    if WEIGHTS.exists():
        st.success("YOLO26n: READY")
    else:
        st.error("Không tìm thấy best.pt")


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="main-title">
        PCB-IND <span class="accent">INSPECTOR</span>
    </div>
    <div class="subtitle">
        AI-POWERED PRINTED CIRCUIT BOARD DEFECT DETECTION SYSTEM
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# NAVIGATION
# ============================================================

tab_dashboard, tab_compare, tab_single, tab_batch, tab_history = st.tabs([
    "📈 Dashboard",
    "⚖️ Model Comparison",
    "🔍 Kiểm tra ảnh",
    "📚 Kiểm tra hàng loạt",
    "📊 Lịch sử kiểm tra",
])

# ============================================================
# TAB 0: DASHBOARD
# ============================================================

with tab_dashboard:

    st.markdown(
        """
        <div class="main-title">
            SYSTEM <span class="accent">DASHBOARD</span>
        </div>
        <div class="subtitle">
            PCB-IND INSPECTION ANALYTICS AND PERFORMANCE OVERVIEW
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_dashboard(limit=500)
# ============================================================
# TAB 1: SINGLE IMAGE
# ============================================================

with tab_compare:

    st.markdown(
        """
        <div class="main-title">
            MODEL <span class="accent">COMPARISON</span>
        </div>
        <div class="subtitle">
            YOLO26n vs D-FINE-n | PCB DEFECT DETECTION
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_model_comparison()
with tab_single:

    st.markdown(
        '<div class="section-title">01 / SINGLE IMAGE INSPECTION</div>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Tải ảnh PCB",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="single_upload",
    )

    if uploaded is not None:

        image_bytes = uploaded.getvalue()
        signature = hashlib.sha256(image_bytes).hexdigest()

        try:
            original = Image.open(
                BytesIO(image_bytes)
            ).convert("RGB")

            st.caption(
                f"{uploaded.name} | "
                f"{original.width} × {original.height}"
            )

            if st.button(
                "🔍 PHÂN TÍCH LỖI PCB",
                type="primary",
                use_container_width=True,
                key="single_run",
            ):

                if not WEIGHTS.exists():
                    st.error("Không tìm thấy YOLO26n best.pt.")

                else:
                    try:
                        with st.spinner(
                            "Đang phân tích ảnh PCB..."
                        ):

                            detector = load_detector(device)

                            _, result, saved = run_prediction(
                                image_bytes,
                                uploaded.name,
                                detector,
                                confidence,
                                iou,
                                image_size,
                            )

                        st.session_state["single_result"] = {
                            "signature": signature,
                            "result": result,
                            "saved": saved,
                            "filename": uploaded.name,
                        }

                        st.success(
                            f"Đã lưu kết quả. ID: {saved['id']}"
                        )

                    except Exception as error:
                        st.error(f"Lỗi nhận diện: {error}")

        except Exception as error:
            st.error(f"Không đọc được ảnh: {error}")

        previous = st.session_state.get("single_result")

        if previous and previous["signature"] == signature:

            result = previous["result"]
            summary = result["summary"]
            detections = result["detections"]

            st.divider()

            st.markdown(
                '<div class="section-title">02 / DETECTION RESULTS</div>',
                unsafe_allow_html=True,
            )

            show_summary(summary)

            original_col, detected_col = st.columns(2)

            with original_col:
                st.markdown("**ORIGINAL IMAGE**")
                st.image(
                    Image.open(BytesIO(image_bytes)).convert("RGB"),
                    use_container_width=True,
                )

            with detected_col:
                st.markdown("**AI DETECTION OUTPUT**")
                st.image(
                    result["annotated_image"],
                    use_container_width=True,
                )

            st.markdown(
                '<div class="section-title">03 / DEFECT STATISTICS</div>',
                unsafe_allow_html=True,
            )

            show_statistics(summary["counts"])

            st.markdown(
                '<div class="section-title">04 / DETECTION DETAILS</div>',
                unsafe_allow_html=True,
            )

            table = make_detection_table(detections)

            st.dataframe(
                table,
                use_container_width=True,
                hide_index=True,
            )

            csv_data = table.to_csv(
                index=False
            ).encode("utf-8-sig")

            json_data = json_download({
                "source_image": uploaded.name,
                "summary": summary,
                "detections": detections,
            })

            export1, export2 = st.columns(2)

            export1.download_button(
                "⬇ Download CSV",
                data=csv_data,
                file_name="pcb_report.csv",
                mime="text/csv",
                use_container_width=True,
            )

            export2.download_button(
                "⬇ Download JSON",
                data=json_data,
                file_name="pcb_report.json",
                mime="application/json",
                use_container_width=True,
            )
            record = get_inspection(previous["saved"]["id"])

            if record:
                try:
                    pdf_path = create_inspection_pdf(record)

                    st.download_button(
                        "📄 DOWNLOAD PDF REPORT",
                        data=pdf_path.read_bytes(),
                        file_name=f"PCB_Report_{record['id']}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                        key=f"single_pdf_{record['id']}",
                    )

                except Exception as error:
                    st.error(f"Không thể tạo PDF: {error}")
            st.caption(
                f"Inspection ID: {previous['saved']['id']}"
            )


# ============================================================
# TAB 2: BATCH INSPECTION
# ============================================================

with tab_batch:

    st.markdown(
        '<div class="section-title">01 / BATCH INSPECTION</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "Tải nhiều ảnh PCB và phân tích lần lượt bằng cùng một mô hình."
    )

    batch_files = st.file_uploader(
        "Chọn nhiều ảnh PCB",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
        key="batch_upload",
    )

    if batch_files:

        st.info(
            f"Đã chọn {len(batch_files)} ảnh. "
            "Giới hạn 20 ảnh trong một lượt để kiểm soát thời gian và bộ nhớ."
        )

        if len(batch_files) > 20:
            st.warning(
                "Chỉ 20 ảnh đầu tiên được đưa vào lượt kiểm tra."
            )

        if st.button(
            "🚀 BẮT ĐẦU KIỂM TRA HÀNG LOẠT",
            type="primary",
            use_container_width=True,
            key="batch_run",
        ):

            if not WEIGHTS.exists():
                st.error("Không tìm thấy YOLO26n best.pt.")

            else:

                files_to_process = batch_files[:20]
                batch_rows = []
                batch_errors = []
                aggregate_counts = {}

                progress = st.progress(0)
                status = st.empty()

                try:

                    detector = load_detector(device)

                    for index, file in enumerate(
                        files_to_process, start=1
                    ):

                        status.write(
                            f"Đang xử lý {index}/"
                            f"{len(files_to_process)}: {file.name}"
                        )

                        try:

                            image_bytes = file.getvalue()

                            _, result, saved = run_prediction(
                                image_bytes,
                                file.name,
                                detector,
                                confidence,
                                iou,
                                image_size,
                            )

                            summary = result["summary"]

                            batch_rows.append({
                                "Tên ảnh": file.name,
                                "Số lỗi": summary["total_detections"],
                                "Số loại lỗi": sum(
                                    value > 0
                                    for value in summary["counts"].values()
                                ),
                                "Inspection ID": saved["id"],
                                "Ảnh kết quả": str(saved["image_path"]),
                            })

                            for name, amount in summary["counts"].items():
                                aggregate_counts[name] = (
                                    aggregate_counts.get(name, 0)
                                    + amount
                                )

                        except Exception as error:

                            batch_errors.append({
                                "file": file.name,
                                "error": str(error),
                            })

                        progress.progress(
                            index / len(files_to_process)
                        )

                    st.session_state["batch_result"] = {
                        "rows": batch_rows,
                        "errors": batch_errors,
                        "counts": aggregate_counts,
                    }

                    status.success(
                        f"Hoàn thành: {len(batch_rows)} ảnh thành công, "
                        f"{len(batch_errors)} ảnh lỗi."
                    )

                except Exception as error:
                    st.error(f"Lỗi batch: {error}")

    batch_result = st.session_state.get("batch_result")

    if batch_result:

        rows = batch_result["rows"]
        errors = batch_result["errors"]
        counts = batch_result["counts"]

        st.divider()

        st.markdown(
            '<div class="section-title">02 / BATCH SUMMARY</div>',
            unsafe_allow_html=True,
        )

        total_defects = sum(row["Số lỗi"] for row in rows)

        m1, m2, m3 = st.columns(3)

        m1.metric("ẢNH THÀNH CÔNG", len(rows))
        m2.metric("TỔNG SỐ LỖI", total_defects)
        m3.metric("ẢNH LỖI XỬ LÝ", len(errors))

        st.markdown(
            '<div class="section-title">03 / BATCH RESULTS</div>',
            unsafe_allow_html=True,
        )

        batch_table = pd.DataFrame(rows)

        if not batch_table.empty:

            st.dataframe(
                batch_table.drop(columns=["Ảnh kết quả"]),
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "⬇ Download batch CSV",
                data=batch_table.drop(
                    columns=["Ảnh kết quả"]
                ).to_csv(index=False).encode("utf-8-sig"),
                file_name="pcb_batch_report.csv",
                mime="text/csv",
            )
            batch_records = [
                get_inspection(row["Inspection ID"])
                for row in rows
            ]

            batch_records = [
                record for record in batch_records if record
            ]

            if batch_records:
                try:
                    batch_pdf_path = create_batch_pdf(batch_records)

                    st.download_button(
                        "📄 DOWNLOAD BATCH PDF",
                        data=batch_pdf_path.read_bytes(),
                        file_name="PCB_Batch_Report.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                        key="batch_pdf_download",
                    )

                except Exception as error:
                    st.error(
                        f"Không thể tạo Batch PDF: {error}"
                    )

            with st.expander("Xem ảnh kết quả đã xử lý"):

                for row in rows[:10]:

                    image_path = Path(row["Ảnh kết quả"])

                    if image_path.exists():

                        st.markdown(
                            f"**{row['Tên ảnh']}**"
                        )

                        st.image(
                            str(image_path),
                            use_container_width=True,
                        )

        if counts:

            st.markdown(
                '<div class="section-title">04 / AGGREGATED DEFECT STATISTICS</div>',
                unsafe_allow_html=True,
            )

            st.bar_chart(
                pd.DataFrame({"Số lượng": counts}),
                height=300,
            )

        if errors:

            with st.expander("Chi tiết ảnh xử lý lỗi"):

                st.dataframe(
                    pd.DataFrame(errors),
                    use_container_width=True,
                    hide_index=True,
                )


# ============================================================
# TAB 3: INSPECTION HISTORY
# ============================================================

with tab_history:

    st.markdown(
        '<div class="section-title">01 / INSPECTION HISTORY</div>',
        unsafe_allow_html=True,
    )

    history = list_inspections(limit=500)

    if not history:

        st.info(
            "Chưa có lịch sử kiểm tra. "
            "Hãy phân tích ít nhất một ảnh PCB trước."
        )

    else:

        history_frame = pd.DataFrame([
            {
                "Inspection ID": item["id"],
                "Thời gian": item["created_at"],
                "Tên ảnh": item["source_name"],
                "Model": item["model_name"],
                "Số lỗi": item["total_detections"],
                "Số loại lỗi": item["defect_types"],
            }
            for item in history
        ])

        total_inspections = len(history)
        total_defects = sum(
            item["total_detections"] for item in history
        )

        total_images = len({
            item["source_name"] for item in history
        })

        h1, h2, h3 = st.columns(3)

        h1.metric("SỐ LẦN KIỂM TRA", total_inspections)
        h2.metric("TÊN ẢNH ĐÃ KIỂM TRA", total_images)
        h3.metric("TỔNG LỖI ĐÃ PHÁT HIỆN", total_defects)

        st.markdown(
            '<div class="section-title">02 / HISTORY TABLE</div>',
            unsafe_allow_html=True,
        )

        search_text = st.text_input(
            "Tìm kiếm theo tên ảnh hoặc Inspection ID",
            key="history_search",
        )

        filtered = history_frame

        if search_text.strip():

            mask = (
                filtered["Tên ảnh"].str.contains(
                    search_text,
                    case=False,
                    na=False,
                )
                |
                filtered["Inspection ID"].str.contains(
                    search_text,
                    case=False,
                    na=False,
                )
            )

            filtered = filtered[mask]

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "⬇ Export history CSV",
            data=filtered.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="pcb_inspection_history.csv",
            mime="text/csv",
        )

        st.markdown(
            '<div class="section-title">03 / INSPECTION DETAIL</div>',
            unsafe_allow_html=True,
        )

        record_ids = [
            item["id"] for item in history
        ]

        selected_id = st.selectbox(
            "Chọn một lần kiểm tra để xem chi tiết",
            record_ids,
            format_func=lambda value: next(
                (
                    f"{item['created_at']} | {item['source_name']} "
                    f"| {item['total_detections']} lỗi"
                    for item in history if item["id"] == value
                ),
                value,
            ),
        )

        record = get_inspection(selected_id)

        if record:

            left, right = st.columns(2)

            with left:

                st.write("**Tên ảnh:**", record["source_name"])
                st.write("**Model:**", record["model_name"])
                st.write("**Thời gian:**", record["created_at"])
                st.write("**Tổng lỗi:**", record["total_detections"])

            counts = json.loads(record["counts_json"])
            detections = json.loads(record["detections_json"])

            with right:

                image_path = ROOT / record["annotated_path"]

                if image_path.is_file():

                    st.image(
                        str(image_path),
                        caption="Ảnh đã nhận diện",
                        use_container_width=True,
                    )

            st.markdown("**Thống kê lỗi:**")
            st.bar_chart(
                pd.DataFrame({"Số lượng": counts}),
                height=250,
            )

            st.markdown("**Chi tiết đối tượng:**")

            st.dataframe(
                make_detection_table(detections),
                use_container_width=True,
                hide_index=True,
            )

            report_path = ROOT / record["report_path"]

            if report_path.is_file():

                st.download_button(
                    "⬇ Download original JSON report",
                    data=report_path.read_bytes(),
                    file_name=f"inspection_{selected_id}.json",
                    mime="application/json",
                )
            try:
                history_pdf = create_inspection_pdf(record)

                st.download_button(
                    "📄 Download Inspection PDF",
                    data=history_pdf.read_bytes(),
                    file_name=f"PCB_Inspection_{selected_id}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key=f"history_pdf_{selected_id}",
                )

            except Exception as error:
                st.error(f"Không thể tạo PDF: {error}")


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        PCB-IND Research Project | YOLO26n Inspection Engine<br>
        AI-assisted visual inspection. Kết quả nhận diện là dấu hiệu
        hình ảnh theo nhãn dữ liệu, không thay thế phép đo kiểm điện
        để xác nhận lỗi ngắn mạch hoặc hở mạch.
    </div>
    """,
    unsafe_allow_html=True,
)
