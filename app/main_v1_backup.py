from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WEIGHTS = (
    ROOT / "results" / "yolo26"
    / "pcb_yolo26n_100e" / "weights" / "best.pt"
)
CLASSES_FILE = ROOT / "classes.json"
OUTPUT_DIR = ROOT / "results" / "inspection"

st.set_page_config(
    page_title="PCB-IND Inspector",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM INTERFACE
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b0d12;
        color: #edf0f5;
    }

    section[data-testid="stSidebar"] {
        background-color: #11151d;
        border-right: 1px solid #292f3a;
    }

    .main-title {
        font-size: 35px;
        font-weight: 850;
        letter-spacing: 1px;
        color: #ffffff;
        margin-bottom: 2px;
    }

    .accent { color: #f04452; }

    .subtitle {
        color: #929baa;
        font-size: 14px;
        margin-bottom: 22px;
    }

    .section-title {
        font-size: 18px;
        font-weight: 700;
        color: #f4f5f7;
        border-left: 3px solid #ef4444;
        padding-left: 10px;
        margin: 15px 0;
    }

    div[data-testid="stMetric"] {
        background: #151a23;
        border: 1px solid #2a303b;
        padding: 15px;
        border-radius: 10px;
    }

    div.stButton > button[kind="primary"] {
        background: #e53946;
        border: 1px solid #e53946;
        color: white;
        font-weight: 700;
        border-radius: 8px;
        min-height: 45px;
    }

    div.stButton > button[kind="primary"]:hover {
        background: #c62836;
        border-color: #c62836;
    }

    .status {
        color: #52d69a;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1px;
    }

    .footer {
        color: #77808f;
        font-size: 12px;
        border-top: 1px solid #292f3a;
        padding-top: 14px;
        margin-top: 35px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner=False)
def load_detector(device: str):
    from src.inference import PCBDetector

    return PCBDetector(
        weights=WEIGHTS,
        classes_file=CLASSES_FILE,
        device=device,
    )


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    filename: str,
    result: dict,
) -> dict[str, str]:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    safe_name = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        Path(filename).stem,
    )[:60]

    prefix = f"{safe_name}_{timestamp}"

    image_path = OUTPUT_DIR / f"{prefix}_detected.jpg"
    json_path = OUTPUT_DIR / f"{prefix}_result.json"

    result["annotated_image"].save(
        image_path,
        format="JPEG",
        quality=95,
    )

    report = {
        "source_image": filename,
        "timestamp": timestamp,
        "summary": result["summary"],
        "detections": result["detections"],
    }

    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "image": str(image_path),
        "json": str(json_path),
    }


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="font-size:24px;font-weight:850;color:white;">
            PCB<span style="color:#ef4444;">-IND</span>
        </div>
        <div style="font-size:11px;color:#8993a2;letter-spacing:2px;">
            INTELLIGENT PCB INSPECTION
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("### ⚙️ Cấu hình nhận diện")

    confidence = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        help="Ngưỡng độ tin cậy tối thiểu của phát hiện.",
    )

    iou = st.slider(
        "IoU threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
    )

    image_size = st.selectbox(
        "Image size",
        options=[640, 800, 1024],
        index=0,
    )

    st.divider()

    st.markdown("### 🖥️ Thiết bị xử lý")

    device_label = st.radio(
        "Chọn thiết bị",
        [
            "CPU (khuyến nghị khi D-FINE đang train)",
            "GPU CUDA (sau khi D-FINE train xong)",
        ],
        index=0,
    )

    device = "cpu" if device_label.startswith("CPU") else "0"

    st.divider()

    st.markdown("### 📦 Model information")

    st.write("**Model:** YOLO26n")
    st.write("**Classes:** 8")
    st.write("**Input size:** 640 × 640")

    if WEIGHTS.exists():
        st.success("YOLO26n weights: READY")
    else:
        st.error("Không tìm thấy best.pt")


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    """
    <div class="main-title">
        PCB-IND <span class="accent">INSPECTOR</span>
    </div>
    <div class="subtitle">
        AI-POWERED PRINTED CIRCUIT BOARD DEFECT DETECTION SYSTEM
    </div>
    <div class="status">● SYSTEM INTERFACE READY</div>
    """,
    unsafe_allow_html=True,
)

st.divider()


# ============================================================
# IMAGE UPLOAD
# ============================================================

st.markdown(
    '<div class="section-title">01 / PCB IMAGE INPUT</div>',
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Chọn ảnh mạch in PCB",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
    help="Hỗ trợ các định dạng JPG, PNG, BMP và WEBP.",
)

if uploaded_file is not None:

    uploaded_bytes = uploaded_file.getvalue()

    signature = hashlib.sha1(uploaded_bytes).hexdigest()

    try:
        original_image = Image.open(
            BytesIO(uploaded_bytes)
        ).convert("RGB")

        st.caption(
            f"File: {uploaded_file.name} | "
            f"Resolution: {original_image.width} × "
            f"{original_image.height}"
        )

        run_detection = st.button(
            "🔍  PHÂN TÍCH LỖI PCB",
            type="primary",
            use_container_width=True,
        )

        if run_detection:

            if not WEIGHTS.is_file():
                st.error("Không tìm thấy model YOLO26n best.pt.")

            else:
                try:
                    with st.spinner(
                        "Đang khởi tạo model và phân tích ảnh PCB..."
                    ):
                        detector = load_detector(device)

                        result = detector.predict(
                            image=original_image,
                            conf=confidence,
                            iou=iou,
                            imgsz=image_size,
                        )

                        saved_paths = save_results(
                            uploaded_file.name,
                            result,
                        )

                    st.session_state["pcb_result"] = {
                        "signature": signature,
                        "filename": uploaded_file.name,
                        "original": original_image,
                        "result": result,
                        "saved_paths": saved_paths,
                    }

                    st.success("Phân tích ảnh PCB hoàn tất!")

                except Exception as error:
                    st.error(f"Lỗi khi nhận diện: {error}")

    except Exception as error:
        st.error(f"Không thể đọc ảnh: {error}")


# ============================================================
# DETECTION RESULTS
# ============================================================

current = st.session_state.get("pcb_result")

if current and uploaded_file is not None:

    if current["signature"] == signature:

        result = current["result"]
        summary = result["summary"]
        detections = result["detections"]

        st.divider()

        st.markdown(
            '<div class="section-title">02 / DETECTION RESULTS</div>',
            unsafe_allow_html=True,
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "TOTAL DEFECTS",
                summary["total_detections"],
            )

        with col2:
            st.metric(
                "DEFECT TYPES",
                sum(v > 0 for v in summary["counts"].values()),
            )

        with col3:
            st.metric(
                "IMAGE RESOLUTION",
                f'{summary["image_width"]} × '
                f'{summary["image_height"]}',
            )

        image_col1, image_col2 = st.columns(2)

        with image_col1:
            st.markdown("**ORIGINAL PCB IMAGE**")
            st.image(
                current["original"],
                use_container_width=True,
            )

        with image_col2:
            st.markdown("**AI DETECTION OUTPUT**")
            st.image(
                result["annotated_image"],
                use_container_width=True,
            )

        # ----------------------------------------------------
        # DEFECT STATISTICS
        # ----------------------------------------------------

        st.divider()

        st.markdown(
            '<div class="section-title">03 / DEFECT STATISTICS</div>',
            unsafe_allow_html=True,
        )

        counts = summary["counts"]

        chart_data = pd.DataFrame({
            "Số lượng": counts,
        })

        st.bar_chart(
            chart_data,
            height=300,
        )

        # ----------------------------------------------------
        # DETECTION TABLE
        # ----------------------------------------------------

        st.divider()

        st.markdown(
            '<div class="section-title">04 / DETECTION DETAILS</div>',
            unsafe_allow_html=True,
        )

        if detections:

            table_rows = []

            for index, item in enumerate(detections, start=1):

                x1, y1, x2, y2 = item["bbox"]

                table_rows.append({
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

            df = pd.DataFrame(table_rows)

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
            )

            # ------------------------------------------------
            # EXPORT
            # ------------------------------------------------

            st.divider()

            st.markdown(
                '<div class="section-title">05 / EXPORT REPORT</div>',
                unsafe_allow_html=True,
            )

            export_col1, export_col2 = st.columns(2)

            csv_data = df.to_csv(
                index=False,
            ).encode("utf-8-sig")

            json_data = json.dumps(
                {
                    "source_image": current["filename"],
                    "summary": summary,
                    "detections": detections,
                },
                ensure_ascii=False,
                indent=2,
            ).encode("utf-8")

            with export_col1:
                st.download_button(
                    "⬇ Download CSV",
                    data=csv_data,
                    file_name="pcb_detection_report.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            with export_col2:
                st.download_button(
                    "⬇ Download JSON",
                    data=json_data,
                    file_name="pcb_detection_report.json",
                    mime="application/json",
                    use_container_width=True,
                )

            st.caption(
                "Ảnh kết quả và JSON cũng được lưu trong "
                "results/inspection/."
            )

        else:
            st.success(
                "Không phát hiện đối tượng nào vượt ngưỡng "
                "confidence hiện tại."
            )

# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        PCB-IND Research Project | YOLO26n Detection Engine<br>
        AI-assisted visual inspection. Kết quả nhận diện là dấu hiệu
        hình ảnh theo nhãn dữ liệu, không thay thế phép đo kiểm điện
        để xác nhận lỗi ngắn mạch hoặc hở mạch.
    </div>
    """,
    unsafe_allow_html=True,
)
