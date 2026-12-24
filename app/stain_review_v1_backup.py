
from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]

MANIFEST = (
    ROOT / "reports" / "stain_audit"
    / "stain_review_manifest.csv"
)

DECISIONS = (
    ROOT / "reports" / "stain_audit"
    / "stain_review_decisions.csv"
)


st.set_page_config(
    page_title="PCB-IND Stain Audit",
    page_icon="🔬",
    layout="wide",
)


def load_manifest():

    if not MANIFEST.exists():
        raise FileNotFoundError(
            f"Không tìm thấy: {MANIFEST}"
        )

    return pd.read_csv(
        MANIFEST,
        keep_default_na=False,
    )


def load_decisions():

    if DECISIONS.exists():
        return pd.read_csv(
            DECISIONS,
            keep_default_na=False,
        )

    return pd.DataFrame()


def draw_annotations(record):

    image_path = Path(str(record["image_path"]))

    if not image_path.is_absolute():
        image_path = ROOT / image_path

    label_path = ROOT / str(record["label_file"])

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    if not label_path.is_file():
        raise FileNotFoundError(label_path)

    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    draw = ImageDraw.Draw(image)

    lines = label_path.read_text(
        encoding="utf-8",
        errors="replace",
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

        color = "red" if is_target else "yellow"
        thickness = 4 if is_target else 2

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=thickness,
        )

        if is_target:
            draw.text(
                (max(0, x1), max(0, y1 - 18)),
                "STAIN - TARGET",
                fill="red",
            )

    return image


def save_decision(record, verdict, note):

    old = load_decisions()

    entry = {
        "reviewed_at": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "split": record["split"],
        "image": record["image"],
        "line": record["line"],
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

        mask = (
            (old["split"].astype(str) == str(record["split"]))
            & (old["image"].astype(str) == str(record["image"]))
            & (old["line"].astype(str) == str(record["line"]))
        )

        old = old.loc[~mask]

    updated = pd.concat(
        [old, pd.DataFrame([entry])],
        ignore_index=True,
    )

    DECISIONS.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    updated.to_csv(
        DECISIONS,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# APPLICATION
# ============================================================

st.title("PCB-IND | STAIN ANNOTATION AUDIT")

st.caption(
    "Visual annotation review | 8-class PCB defect dataset"
)

try:
    manifest = load_manifest()
except Exception as error:
    st.error(str(error))
    st.stop()

decisions = load_decisions()

st.markdown("### 01 / DATASET OVERVIEW")

c1, c2, c3 = st.columns(3)

c1.metric("TOTAL STAIN BOXES", len(manifest))

c2.metric(
    "REVIEWED",
    len(decisions.drop_duplicates(
        subset=["split", "image", "line"]
    )) if not decisions.empty else 0,
)

c3.metric(
    "REMAINING",
    max(
        0,
        len(manifest) - (
            len(decisions.drop_duplicates(
                subset=["split", "image", "line"]
            )) if not decisions.empty else 0
        ),
    ),
)

st.divider()

st.markdown("### 02 / SELECT ANNOTATIONS")

category = st.selectbox(
    "Nhóm cần rà soát",
    [
        "Tất cả bất thường",
        "OUT_OF_BOUNDS",
        "LARGE_BOX",
        "SMALL_BOX",
        "NORMAL",
    ],
)

split = st.selectbox(
    "Dataset split",
    ["Tất cả", "train", "val", "test"],
)

filtered = manifest.copy()

if category == "Tất cả bất thường":
    filtered = filtered[
        filtered["review_status"] != "NORMAL"
    ]

elif category != "NORMAL":
    filtered = filtered[
        filtered["review_status"].astype(str).str.contains(
            category,
            regex=False,
        )
    ]

else:
    filtered = filtered[
        filtered["review_status"] == "NORMAL"
    ]

if split != "Tất cả":
    filtered = filtered[
        filtered["split"] == split
    ]

if not filtered.empty:

    filtered = filtered.reset_index(drop=True)

    selected_index = st.selectbox(
        "Chọn annotation",
        options=list(filtered.index),
        format_func=lambda i: (
            f"{filtered.iloc[i]['split']} | "
            f"{filtered.iloc[i]['image']} | "
            f"Line {filtered.iloc[i]['line']} | "
            f"{filtered.iloc[i]['review_status']}"
        ),
    )

    record = filtered.iloc[selected_index]

    st.divider()

    st.markdown("### 03 / VISUAL INSPECTION")

    left, right = st.columns([1.5, 1])

    with left:

        try:

            annotated_image = draw_annotations(record)

            st.image(
                annotated_image,
                caption=(
                    "Khung đỏ: annotation đang chọn | "
                    "Khung vàng: các stain khác trong ảnh"
                ),
                use_container_width=True,
            )

        except Exception as error:
            st.error(f"Không hiển thị được ảnh: {error}")

    with right:

        st.markdown("**ANNOTATION INFORMATION**")

        st.write("Image:", record["image"])
        st.write("Split:", record["split"])
        st.write("Label line:", record["line"])

        st.write(
            "Current area:",
            f"{float(record['area_percent']):.4f}%",
        )

        st.write(
            "Review flags:",
            record["review_status"],
        )

        st.markdown("**Normalized coordinates**")

        st.code(
            f"cx = {record['cx']}\n"
            f"cy = {record['cy']}\n"
            f"w  = {record['width']}\n"
            f"h  = {record['height']}"
        )

    st.divider()

    st.markdown("### 04 / REVIEW DECISION")

    previous = load_decisions()

    matching = pd.DataFrame()

    if not previous.empty:

        matching = previous[
            (previous["split"].astype(str) == str(record["split"]))
            & (previous["image"].astype(str) == str(record["image"]))
            & (previous["line"].astype(str) == str(record["line"]))
        ]

    verdicts = [
        "Đúng - giữ nguyên",
        "Khoanh thiếu stain",
        "Khoanh thừa nền PCB",
        "Sai nhãn - không phải stain",
        "Cần kiểm tra thêm",
    ]

    previous_verdict = (
        matching.iloc[-1]["verdict"]
        if not matching.empty else verdicts[0]
    )

    default_index = (
        verdicts.index(previous_verdict)
        if previous_verdict in verdicts else 0
    )

    uid = (
        f"{record['split']}_{record['image']}_{record['line']}"
        .replace(".", "_")
        .replace(" ", "_")
    )

    with st.form(f"review_form_{uid}"):

        verdict = st.radio(
            "Kết luận annotation",
            verdicts,
            index=default_index,
            key=f"verdict_{uid}",
        )

        default_note = (
            matching.iloc[-1]["notes"]
            if not matching.empty else ""
        )

        note = st.text_area(
            "Ghi chú",
            value=default_note,
            placeholder="Ghi chú lý do cần sửa hoặc giữ nhãn...",
            key=f"note_{uid}",
        )

        submitted = st.form_submit_button(
            "💾 LƯU KẾT QUẢ RÀ SOÁT",
            use_container_width=True,
        )

        if submitted:

            save_decision(
                record,
                verdict,
                note,
            )

            st.success(
                "Đã lưu kết quả rà soát. "
                "Annotation gốc không bị thay đổi."
            )

            st.rerun()

else:
    st.info("Không có annotation phù hợp với bộ lọc.")

st.divider()

st.markdown("### 05 / REVIEW PROGRESS")

decisions = load_decisions()

if decisions.empty:
    st.info("Chưa có annotation nào được rà soát.")
else:

    st.dataframe(
        decisions[
            [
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
        data=decisions.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="stain_review_decisions.csv",
        mime="text/csv",
    )

st.caption(
    "PCB-IND | Stain annotation audit | "
    "Original YOLO labels are read-only."
)
