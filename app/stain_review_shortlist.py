
from __future__ import annotations

from pathlib import Path
from datetime import datetime
from io import BytesIO
import hashlib

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

AUDIT_DIR = ROOT / "reports" / "stain_audit"

SHORTLIST = AUDIT_DIR / "stain_review_shortlist.csv"
MANIFEST = AUDIT_DIR / "stain_review_manifest.csv"

DECISIONS = AUDIT_DIR / "stain_shortlist_decisions.csv"

PAGE_SIZE_OPTIONS = [6, 12, 18, 24]
GRID_COLUMNS = 3

VERDICTS = [
    "-- Chưa đánh giá --",
    "Đúng - giữ nguyên",
    "Có box khoanh thiếu",
    "Có box khoanh thừa",
    "Có box vượt biên cần sửa",
    "Có box sai nhãn",
    "Cần kiểm tra thêm",
]

PRIORITIES = [
    "Tất cả",
    "HIGH",
    "SAMPLE_SMALL",
    "SAMPLE_NORMAL",
]


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="PCB-IND Stain Review V3",
    page_icon="🔬",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: #0b0d12;
        color: #edf0f5;
    }

    section[data-testid="stSidebar"] {
        background: #11151d;
    }

    .review-title {
        font-size: 32px;
        font-weight: 850;
        color: white;
    }

    .review-accent {
        color: #ef4444;
    }

    .review-subtitle {
        color: #929baa;
        font-size: 12px;
        margin-bottom: 20px;
    }

    div[data-testid="stMetric"] {
        background: #151a23;
        border: 1px solid #2a303b;
        border-radius: 10px;
        padding: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATA
# ============================================================

@st.cache_data(show_spinner=False)
def load_csv(path_string):

    path = Path(path_string)

    return pd.read_csv(
        path,
        keep_default_na=False,
    )


def make_review_id(split, image):

    return f"{split}|{image}"


def load_decisions():

    if not DECISIONS.exists():
        return pd.DataFrame()

    df = pd.read_csv(
        DECISIONS,
        keep_default_na=False,
    )

    return df


def save_decision(record, verdict, note, boxes):

    old = load_decisions()

    review_id = make_review_id(
        record["split"],
        record["image"],
    )

    entry = {
        "review_id": review_id,
        "reviewed_at": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "split": record["split"],
        "image": record["image"],
        "priority": record["priority"],
        "reason": record["reason"],
        "box_count": len(boxes),
        "verdict": verdict,
        "notes": note,
        "label_file": record["label_file"],
        "box_lines": ", ".join(
            str(int(box["line"])) for box in boxes
        ),
    }

    if not old.empty:

        old = old[
            old["review_id"].astype(str) != review_id
        ]

    updated = pd.concat(
        [old, pd.DataFrame([entry])],
        ignore_index=True,
    )

    DECISIONS.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = DECISIONS.with_suffix(".tmp.csv")

    updated.to_csv(
        temp_path,
        index=False,
        encoding="utf-8-sig",
    )

    temp_path.replace(DECISIONS)


# ============================================================
# IMAGE LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def get_image_bytes(path_string):

    path = Path(path_string)

    if not path.is_absolute():
        path = ROOT / path

    if not path.is_file():
        raise FileNotFoundError(str(path))

    return path.read_bytes()


def get_box_flags(box):

    flags = []

    x1 = float(box["x1"])
    y1 = float(box["y1"])
    x2 = float(box["x2"])
    y2 = float(box["y2"])

    overflow = max(
        0,
        -x1,
        -y1,
        x2 - 1,
        y2 - 1,
    )

    area = (x2 - x1) * (y2 - y1) * 100

    if overflow > 0.001:
        flags.append("OUT_OF_BOUNDS")

    if area > 50:
        flags.append("LARGE_BOX")

    if 0 < area < 1:
        flags.append("SMALL_BOX")

    return flags


def draw_image(record, boxes):

    raw = get_image_bytes(
        str(record["image_path"])
    )

    image = Image.open(
        BytesIO(raw)
    ).convert("RGB")

    width, height = image.size

    draw = ImageDraw.Draw(image)

    for box in boxes:

        x1 = float(box["x1"]) * width
        y1 = float(box["y1"]) * height
        x2 = float(box["x2"]) * width
        y2 = float(box["y2"]) * height

        flags = get_box_flags(box)

        # Red: suspicious annotation.
        # Yellow: other stain annotation.
        color = "#ff3838" if flags else "#ffd43b"

        thickness = max(
            2,
            min(6, width // 350),
        )

        # Clip only for visualization.
        # Original coordinates remain unchanged.
        draw.rectangle(
            (
                max(0, x1),
                max(0, y1),
                min(width - 1, x2),
                min(height - 1, y2),
            ),
            outline=color,
            width=thickness,
        )

        text = f"Line {int(box['line'])}"

        if flags:
            text += " | " + ",".join(flags)

        draw.text(
            (
                max(0, min(x1, width - 250)),
                max(0, min(y1, height - 25)),
            ),
            text,
            fill=color,
        )

    return image


def get_image_boxes(manifest, split, image):

    rows = manifest[
        (manifest["split"].astype(str) == str(split))
        & (manifest["image"].astype(str) == str(image))
    ]

    boxes = []

    for _, item in rows.iterrows():

        boxes.append({
            "line": int(item["line"]),
            "x1": float(item["x1"]),
            "y1": float(item["y1"]),
            "x2": float(item["x2"]),
            "y2": float(item["y2"]),
            "area_percent": float(item["area_percent"]),
            "review_status": str(item["review_status"]),
        })

    return boxes


def image_key(record):

    raw = make_review_id(
        record["split"],
        record["image"],
    )

    return hashlib.md5(
        raw.encode("utf-8")
    ).hexdigest()[:12]


# ============================================================
# LOAD FILES
# ============================================================

st.markdown(
    """
    <div class="review-title">
        STAIN <span class="review-accent">REVIEW V3</span>
    </div>
    <div class="review-subtitle">
        RISK-BASED ANNOTATION AUDIT | PCB-IND RESEARCH PROJECT
    </div>
    """,
    unsafe_allow_html=True,
)

if not SHORTLIST.exists() or not MANIFEST.exists():

    st.error(
        "Không tìm thấy shortlist hoặc manifest. "
        "Hãy chạy lại build_stain_shortlist.py."
    )

    st.stop()

try:

    shortlist = load_csv(str(SHORTLIST))
    manifest = load_csv(str(MANIFEST))
    decisions = load_decisions()

except Exception as error:

    st.error(f"Lỗi đọc dữ liệu: {error}")
    st.stop()


required = [
    "split",
    "image",
    "image_path",
    "label_file",
    "priority",
    "reason",
]

missing = [
    col for col in required
    if col not in shortlist.columns
]

if missing:

    st.error(f"Shortlist thiếu cột: {missing}")
    st.stop()


# ============================================================
# REVIEW STATUS
# ============================================================

shortlist["review_id"] = shortlist.apply(
    lambda row: make_review_id(
        row["split"],
        row["image"],
    ),
    axis=1,
)

if not decisions.empty:

    reviewed_ids = set(
        decisions["review_id"].astype(str)
    )

else:

    reviewed_ids = set()

shortlist["reviewed"] = (
    shortlist["review_id"].isin(reviewed_ids)
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="font-size:25px;font-weight:850;color:white">
            PCB<span style="color:#ef4444">-IND</span>
        </div>
        <div style="font-size:11px;color:#929baa">
            STAIN REVIEW V3
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    per_page = st.selectbox(
        "Ảnh mỗi trang",
        PAGE_SIZE_OPTIONS,
        index=1,
    )

    priority_filter = st.selectbox(
        "Nhóm ưu tiên",
        PRIORITIES,
    )

    split_filter = st.selectbox(
        "Dataset split",
        ["Tất cả", "train", "val", "test"],
    )

    status_filter = st.selectbox(
        "Trạng thái",
        ["Tất cả", "Chưa rà soát", "Đã rà soát"],
    )

    search = st.text_input(
        "Tìm tên ảnh",
        placeholder="Ví dụ: 5800_b_036",
    )

    st.divider()

    if st.button(
        "🔄 Làm mới dữ liệu",
        use_container_width=True,
    ):

        st.cache_data.clear()
        st.rerun()

    st.caption(
        "Chỉ đọc ảnh và nhãn gốc. "
        "Không ghi đè các file YOLO."
    )


# ============================================================
# METRICS
# ============================================================

total_images = len(shortlist)

reviewed_count = int(
    shortlist["reviewed"].sum()
)

remaining = total_images - reviewed_count

st.markdown("### 01 / REVIEW PROGRESS")

c1, c2, c3, c4 = st.columns(4)

c1.metric("SHORTLIST IMAGES", total_images)
c2.metric("REVIEWED", reviewed_count)
c3.metric("REMAINING", remaining)
c4.metric(
    "COMPLETION",
    f"{reviewed_count / total_images * 100:.1f}%"
    if total_images else "0%",
)

st.progress(
    reviewed_count / total_images
    if total_images else 0
)


# ============================================================
# APPLY FILTERS
# ============================================================

filtered = shortlist.copy()

if priority_filter != "Tất cả":

    filtered = filtered[
        filtered["priority"] == priority_filter
    ]

if split_filter != "Tất cả":

    filtered = filtered[
        filtered["split"] == split_filter
    ]

if status_filter == "Chưa rà soát":

    filtered = filtered[
        ~filtered["reviewed"]
    ]

elif status_filter == "Đã rà soát":

    filtered = filtered[
        filtered["reviewed"]
    ]

if search.strip():

    filtered = filtered[
        filtered["image"].astype(str).str.contains(
            search.strip(),
            case=False,
            regex=False,
            na=False,
        )
    ]

priority_order = {
    "HIGH": 0,
    "SAMPLE_SMALL": 1,
    "SAMPLE_NORMAL": 2,
}

filtered["_order"] = filtered["priority"].map(
    priority_order
).fillna(3)

filtered = filtered.sort_values(
    ["_order", "split", "image"]
).reset_index(drop=True)


# ============================================================
# PAGINATION
# ============================================================

st.divider()

st.markdown("### 02 / SELECTED IMAGES")

if filtered.empty:

    st.info("Không có ảnh nào phù hợp với bộ lọc.")

else:

    total_pages = max(
        1,
        (len(filtered) + per_page - 1) // per_page,
    )

    page_identity = (
        f"{priority_filter}_{split_filter}_"
        f"{status_filter}_{search}_{per_page}"
    )

    page_hash = hashlib.md5(
        page_identity.encode("utf-8")
    ).hexdigest()[:10]

    page = st.selectbox(
        "Trang",
        options=list(range(1, total_pages + 1)),
        format_func=lambda value: (
            f"Trang {value}/{total_pages}"
        ),
        key=f"shortlist_page_{page_hash}",
    )

    start = (page - 1) * per_page
    end = min(start + per_page, len(filtered))

    page_records = filtered.iloc[start:end]

    st.caption(
        f"Đang xem ảnh {start + 1}–{end} "
        f"trên {len(filtered)} ảnh được lọc."
    )

    # ========================================================
    # IMAGE GRID
    # ========================================================

    st.markdown("### 03 / VISUAL REVIEW")

    st.info(
        "Đỏ: box có dấu hiệu bất thường. "
        "Vàng: box stain còn lại trong ảnh. "
        "Nhiều box cùng ảnh sẽ được hiển thị chung."
    )

    for row_start in range(
        0,
        len(page_records),
        GRID_COLUMNS,
    ):

        columns = st.columns(GRID_COLUMNS)

        batch = page_records.iloc[
            row_start:row_start + GRID_COLUMNS
        ]

        for column, (_, row) in zip(columns, batch.iterrows()):

            record = row.to_dict()
            uid = image_key(record)

            boxes = get_image_boxes(
                manifest,
                record["split"],
                record["image"],
            )

            with column:

                st.markdown("---")

                st.markdown(
                    f"**{record['image']}**"
                )

                st.caption(
                    f"{record['split'].upper()} | "
                    f"{record['priority']}"
                )

                st.caption(
                    f"Reason: {record['reason']}"
                )

                try:

                    preview = draw_image(
                        record,
                        boxes,
                    )

                    st.image(
                        preview,
                        use_container_width=True,
                    )

                except Exception as error:

                    st.error(
                        f"Không hiển thị được ảnh: {error}"
                    )

                st.write(
                    f"**Số box stain:** {len(boxes)}"
                )

                suspicious = sum(
                    bool(get_box_flags(box))
                    for box in boxes
                )

                st.caption(
                    f"Box cần chú ý: {suspicious}"
                )

                previous = (
                    decisions[
                        decisions["review_id"].astype(str)
                        == make_review_id(
                            record["split"],
                            record["image"],
                        )
                    ]
                    if not decisions.empty
                    else pd.DataFrame()
                )

                old_verdict = (
                    str(previous.iloc[-1]["verdict"])
                    if not previous.empty
                    else VERDICTS[0]
                )

                old_note = (
                    str(previous.iloc[-1]["notes"])
                    if not previous.empty
                    else ""
                )

                try:
                    default_index = VERDICTS.index(
                        old_verdict
                    )
                except ValueError:
                    default_index = 0

                with st.form(
                    key=f"shortlist_form_{uid}"
                ):

                    verdict = st.selectbox(
                        "Kết luận cho ảnh",
                        VERDICTS,
                        index=default_index,
                        key=f"shortlist_verdict_{uid}",
                    )

                    note = st.text_input(
                        "Ghi chú / số dòng cần sửa",
                        value=old_note,
                        placeholder="Ví dụ: Line 1 cần thu hẹp box",
                        key=f"shortlist_note_{uid}",
                    )

                    submitted = st.form_submit_button(
                        "💾 LƯU ĐÁNH GIÁ",
                        use_container_width=True,
                    )

                    if submitted:

                        if verdict == VERDICTS[0]:

                            st.warning(
                                "Hãy chọn kết luận trước khi lưu."
                            )

                        else:

                            try:

                                save_decision(
                                    record,
                                    verdict,
                                    note,
                                    boxes,
                                )

                                st.success(
                                    "Đã lưu kết quả rà soát."
                                )

                                st.rerun()

                            except Exception as error:

                                st.error(
                                    f"Lỗi lưu kết quả: {error}"
                                )


# ============================================================
# REVIEW SUMMARY
# ============================================================

st.divider()

st.markdown("### 04 / REVIEW SUMMARY")

current_decisions = load_decisions()

if current_decisions.empty:

    st.info("Chưa có ảnh nào được đánh giá.")

else:

    summary = (
        current_decisions["verdict"]
        .value_counts()
        .rename_axis("Kết luận")
        .reset_index(name="Số ảnh")
    )

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Xem nhật ký đánh giá"):

        st.dataframe(
            current_decisions,
            use_container_width=True,
            hide_index=True,
        )

    st.download_button(
        "⬇ EXPORT REVIEW CSV",
        data=current_decisions.to_csv(
            index=False,
        ).encode("utf-8-sig"),
        file_name="stain_shortlist_decisions.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <hr>
    <div style="font-size:12px;color:#77808f">
        PCB-IND Research Project | Stain Review V3<br>
        Original YOLO labels are read-only.
    </div>
    """,
    unsafe_allow_html=True,
)
