
from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MANIFEST = (
    ROOT / "reports" / "stain_audit"
    / "stain_review_manifest.csv"
)

DECISIONS = (
    ROOT / "reports" / "stain_audit"
    / "stain_review_decisions.csv"
)

PER_PAGE = 12
GRID_COLUMNS = 3

VERDICTS = [
    "-- Chọn kết luận --",
    "Đúng - giữ nguyên",
    "Khoanh thiếu stain",
    "Khoanh thừa nền PCB",
    "Sai nhãn - không phải stain",
    "Cần kiểm tra thêm",
]

STATUS_OPTIONS = [
    "Tất cả",
    "Chưa rà soát",
    "Đã rà soát",
]

FILTER_OPTIONS = [
    "Tất cả bất thường",
    "OUT_OF_BOUNDS",
    "LARGE_BOX",
    "SMALL_BOX",
    "NORMAL",
]


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="PCB-IND Stain Audit V2",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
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

    .audit-title {
        font-size: 32px;
        font-weight: 850;
        color: #ffffff;
    }

    .audit-accent {
        color: #ef4444;
    }

    .audit-subtitle {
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
# DATA FUNCTIONS
# ============================================================

def load_manifest():

    if not MANIFEST.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy manifest: {MANIFEST}"
        )

    df = pd.read_csv(
        MANIFEST,
        keep_default_na=False,
    )

    required = {
        "split",
        "image",
        "image_path",
        "label_file",
        "line",
        "cx",
        "cy",
        "width",
        "height",
        "area_percent",
        "review_status",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Manifest thiếu các cột: {sorted(missing)}"
        )

    for column in [
        "cx", "cy", "width", "height", "area_percent"
    ]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df["line"] = pd.to_numeric(
        df["line"], errors="coerce"
    )

    return df.dropna(
        subset=["cx", "cy", "width", "height", "line"]
    ).reset_index(drop=True)


def make_review_id(split, image, line):

    return (
        f"{split}|{image}|{int(float(line))}"
    )


def load_decisions():

    if not DECISIONS.is_file():
        return pd.DataFrame()

    try:
        df = pd.read_csv(
            DECISIONS,
            keep_default_na=False,
        )

        if df.empty:
            return df

        if "review_id" not in df.columns:

            df["review_id"] = df.apply(
                lambda r: make_review_id(
                    r["split"],
                    r["image"],
                    r["line"],
                ),
                axis=1,
            )

        return df

    except Exception as error:
        st.error(f"Không đọc được lịch sử rà soát: {error}")
        return pd.DataFrame()


def save_decision(record, verdict, note):

    old = load_decisions()

    review_id = make_review_id(
        record["split"],
        record["image"],
        record["line"],
    )

    entry = {
        "review_id": review_id,
        "reviewed_at": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "split": record["split"],
        "image": record["image"],
        "line": int(record["line"]),
        "label_file": record["label_file"],
        "verdict": verdict,
        "notes": note,
        "original_cx": record["cx"],
        "original_cy": record["cy"],
        "original_width": record["width"],
        "original_height": record["height"],
        "review_status": record["review_status"],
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
# IMAGE FUNCTIONS
# ============================================================

def get_font(size=20):

    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
    ]

    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size)
            except Exception:
                pass

    return ImageFont.load_default()


@st.cache_data(show_spinner=False)
def load_image_bytes(path_string):

    path = Path(path_string)

    if not path.is_absolute():
        path = ROOT / path

    if not path.is_file():
        raise FileNotFoundError(str(path))

    return path.read_bytes()


@st.cache_data(show_spinner=False)
def load_label_text(path_string):

    path = Path(path_string)

    if not path.is_absolute():
        path = ROOT / path

    if not path.is_file():
        raise FileNotFoundError(str(path))

    return path.read_text(
        encoding="utf-8",
        errors="replace",
    )


def draw_annotations(record):

    image_bytes = load_image_bytes(
        str(record["image_path"])
    )

    image = Image.open(
        __import__("io").BytesIO(image_bytes)
    ).convert("RGB")

    width, height = image.size

    draw = ImageDraw.Draw(image)

    font = get_font(max(12, width // 80))

    lines = load_label_text(
        str(record["label_file"])
    ).splitlines()

    target_line = int(record["line"])

    for line_no, line in enumerate(lines, start=1):

        parts = line.split()

        if len(parts) != 5:
            continue

        try:
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
        except ValueError:
            continue

        if cls != 5:
            continue

        x1 = (cx - w / 2) * width
        y1 = (cy - h / 2) * height
        x2 = (cx + w / 2) * width
        y2 = (cy + h / 2) * height

        is_target = line_no == target_line

        color = "#ff3030" if is_target else "#ffd43b"
        thickness = max(2, width // 350) if is_target else 2

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=thickness,
        )

        if is_target:

            label = "STAIN TARGET"

            try:
                text_box = draw.textbbox(
                    (0, 0), label, font=font
                )
                text_width = text_box[2] - text_box[0]
                text_height = text_box[3] - text_box[1]
            except Exception:
                text_width, text_height = 100, 20

            tx = max(0, min(x1, width - text_width - 8))
            ty = max(0, y1 - text_height - 8)

            draw.rectangle(
                (
                    tx,
                    ty,
                    tx + text_width + 8,
                    ty + text_height + 6,
                ),
                fill="#ff3030",
            )

            draw.text(
                (tx + 4, ty + 2),
                label,
                fill="white",
                font=font,
            )

    return image


def image_fingerprint(record):

    identity = make_review_id(
        record["split"],
        record["image"],
        record["line"],
    )

    return hashlib.md5(
        identity.encode("utf-8")
    ).hexdigest()[:12]


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="audit-title">
            PCB<span class="audit-accent">-IND</span>
        </div>
        <div class="audit-subtitle">
            STAIN ANNOTATION AUDIT V2
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("### Review settings")

    per_page = st.selectbox(
        "Số annotation mỗi trang",
        [6, 12, 18, 24],
        index=1,
    )

    st.caption(
        "Khuyến nghị 12 ảnh/trang để cân bằng "
        "tốc độ tải và khả năng quan sát."
    )

    st.divider()

    st.markdown("### Legend")

    st.markdown(
        """
        <span style="color:#ff3030;">■</span> Stain đang chọn

        <span style="color:#ffd43b;">■</span> Stain khác trong ảnh
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    if st.button(
        "🔄 Tải lại dữ liệu",
        use_container_width=True,
    ):
        st.cache_data.clear()
        st.rerun()


# ============================================================
# LOAD DATA
# ============================================================

st.markdown(
    """
    <div class="audit-title">
        STAIN <span class="audit-accent">ANNOTATION REVIEW</span>
    </div>
    <div class="audit-subtitle">
        VISUAL QUALITY CONTROL | YOLO DATASET | 8 DEFECT CLASSES
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    manifest = load_manifest()
    decisions = load_decisions()

except Exception as error:
    st.error(str(error))
    st.stop()


# ============================================================
# REVIEW STATUS
# ============================================================

if not decisions.empty:

    reviewed_ids = set(
        decisions["review_id"].astype(str)
    )

else:
    reviewed_ids = set()


manifest["review_id"] = manifest.apply(
    lambda r: make_review_id(
        r["split"],
        r["image"],
        r["line"],
    ),
    axis=1,
)

manifest["reviewed"] = (
    manifest["review_id"].isin(reviewed_ids)
)


# ============================================================
# OVERVIEW
# ============================================================

total = len(manifest)
reviewed_count = int(manifest["reviewed"].sum())
remaining = total - reviewed_count

st.markdown("### 01 / REVIEW PROGRESS")

m1, m2, m3, m4 = st.columns(4)

m1.metric("TOTAL ANNOTATIONS", total)
m2.metric("REVIEWED", reviewed_count)
m3.metric("REMAINING", remaining)
m4.metric(
    "PROGRESS",
    f"{reviewed_count / total * 100:.1f}%" if total else "0%",
)

st.progress(
    reviewed_count / total if total else 0
)


# ============================================================
# FILTERS
# ============================================================

st.markdown("### 02 / FILTER ANNOTATIONS")

filter_col1, filter_col2, filter_col3 = st.columns(3)

with filter_col1:

    category = st.selectbox(
        "Nhóm annotation",
        FILTER_OPTIONS,
        key="audit_category_v2",
    )

with filter_col2:

    split = st.selectbox(
        "Dataset split",
        ["Tất cả", "train", "val", "test"],
        key="audit_split_v2",
    )

with filter_col3:

    review_filter = st.selectbox(
        "Trạng thái rà soát",
        STATUS_OPTIONS,
        key="audit_status_v2",
    )

search = st.text_input(
    "Tìm theo tên ảnh",
    placeholder="Ví dụ: 5800_b_036",
    key="audit_search_v2",
)


# ============================================================
# APPLY FILTERS
# ============================================================

filtered = manifest.copy()

if category == "Tất cả bất thường":

    filtered = filtered[
        filtered["review_status"] != "NORMAL"
    ]

elif category == "NORMAL":

    filtered = filtered[
        filtered["review_status"] == "NORMAL"
    ]

else:

    filtered = filtered[
        filtered["review_status"].astype(str).str.contains(
            category,
            regex=False,
            na=False,
        )
    ]


if split != "Tất cả":

    filtered = filtered[
        filtered["split"] == split
    ]


if review_filter == "Chưa rà soát":

    filtered = filtered[
        ~filtered["reviewed"]
    ]

elif review_filter == "Đã rà soát":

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


# Prioritize suspicious annotation.
def review_priority(value):

    value = str(value)

    if "OUT_OF_BOUNDS" in value:
        return 0

    if "LARGE_BOX" in value:
        return 1

    if "SMALL_BOX" in value:
        return 2

    return 3


if not filtered.empty:

    filtered["_priority"] = (
        filtered["review_status"].map(review_priority)
    )

    filtered = filtered.sort_values(
        by=["_priority", "split", "image", "line"],
        kind="stable",
    ).reset_index(drop=True)


# ============================================================
# FILTER SUMMARY
# ============================================================

st.caption(
    f"Đang lọc được **{len(filtered)} annotation** "
    f"trên tổng số {total}."
)

if filtered.empty:

    st.info("Không có annotation phù hợp với bộ lọc.")

    if not decisions.empty:
        st.dataframe(
            decisions,
            use_container_width=True,
            hide_index=True,
        )

    st.stop()


# ============================================================
# PAGINATION
# ============================================================

total_pages = max(
    1,
    (len(filtered) + per_page - 1) // per_page,
)

if "audit_page_v2" not in st.session_state:
    st.session_state["audit_page_v2"] = 1

if st.session_state["audit_page_v2"] > total_pages:
    st.session_state["audit_page_v2"] = 1

if st.session_state["audit_page_v2"] < 1:
    st.session_state["audit_page_v2"] = 1

page_col1, page_col2, page_col3 = st.columns([1, 2, 1])

with page_col2:

    page = st.number_input(
        "Trang",
        min_value=1,
        max_value=total_pages,
        step=1,
        key="audit_page_v2",
    )

start = (int(page) - 1) * per_page
end = min(start + per_page, len(filtered))

page_records = filtered.iloc[start:end]

st.caption(
    f"Đang xem annotation {start + 1}–{end} "
    f"trên tổng {len(filtered)} | "
    f"Trang {int(page)}/{total_pages}"
)


# ============================================================
# GRID REVIEW CARDS
# ============================================================

st.markdown("### 03 / VISUAL ANNOTATION REVIEW")

st.info(
    "Khung đỏ: annotation đang rà soát. "
    "Khung vàng: các stain khác trong cùng ảnh. "
    "Việc đánh giá không làm thay đổi nhãn gốc."
)

for row_start in range(
    0,
    len(page_records),
    GRID_COLUMNS,
):

    card_columns = st.columns(GRID_COLUMNS)

    batch = page_records.iloc[
        row_start:row_start + GRID_COLUMNS
    ]

    for column, (_, row) in zip(card_columns, batch.iterrows()):

        record = row.to_dict()

        uid = image_fingerprint(record)

        with column:

            st.markdown("---")

            st.markdown(
                f"**{record['image']}**"
            )

            st.caption(
                f"{str(record['split']).upper()} | "
                f"Line {int(record['line'])}"
            )

            try:

                annotated = draw_annotations(record)

                st.image(
                    annotated,
                    use_container_width=True,
                )

            except Exception as error:

                st.error(
                    f"Không đọc được ảnh: {error}"
                )

            st.caption(
                f"Box area: {float(record['area_percent']):.4f}%"
            )

            st.caption(
                f"Flag: {record['review_status']}"
            )

            # Find existing decision.
            previous = decisions[
                decisions["review_id"].astype(str)
                == str(record["review_id"])
            ] if not decisions.empty else pd.DataFrame()

            old_verdict = (
                str(previous.iloc[-1]["verdict"])
                if not previous.empty else VERDICTS[0]
            )

            old_note = (
                str(previous.iloc[-1]["notes"])
                if not previous.empty else ""
            )

            try:
                default_index = VERDICTS.index(old_verdict)
            except ValueError:
                default_index = 0

            with st.form(
                key=f"review_form_{uid}"
            ):

                verdict = st.selectbox(
                    "Kết luận",
                    VERDICTS,
                    index=default_index,
                    key=f"verdict_{uid}",
                )

                note = st.text_input(
                    "Ghi chú",
                    value=old_note,
                    key=f"note_{uid}",
                )

                submitted = st.form_submit_button(
                    "💾 Lưu đánh giá",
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
                            )

                            st.success("Đã lưu.")

                            st.rerun()

                        except Exception as error:

                            st.error(
                                f"Không lưu được: {error}"
                            )


# ============================================================
# REVIEW SUMMARY
# ============================================================

st.divider()

st.markdown("### 04 / REVIEW SUMMARY")

current_decisions = load_decisions()

if current_decisions.empty:

    st.info("Chưa có annotation nào được rà soát.")

else:

    verdict_summary = (
        current_decisions["verdict"]
        .value_counts()
        .rename_axis("Kết luận")
        .reset_index(name="Số lượng")
    )

    st.dataframe(
        verdict_summary,
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Xem toàn bộ nhật ký rà soát"):

        st.dataframe(
            current_decisions[
                [
                    "reviewed_at",
                    "split",
                    "image",
                    "line",
                    "verdict",
                    "notes",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.download_button(
        "⬇ DOWNLOAD REVIEW CSV",
        data=current_decisions.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="stain_review_decisions.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <hr>
    <div style="color:#77808f;font-size:12px;">
        PCB-IND Research Project | Stain Annotation Audit V2<br>
        Read-only original labels | Review decisions stored separately
    </div>
    """,
    unsafe_allow_html=True,
)
