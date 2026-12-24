
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

YOLO_CSV = (
    ROOT / "results" / "yolo26"
    / "pcb_yolo26n_100e" / "results.csv"
)

DFINE_LOG = (
    ROOT / "results" / "dfine"
    / "pcb_dfine_n_100e" / "log.txt"
)


def safe_float(value: Any):
    try:
        result = float(value)
        return result if pd.notna(result) else None
    except (TypeError, ValueError):
        return None


def calculate_f1(precision, recall):

    if precision is None or recall is None:
        return None

    denominator = precision + recall

    if denominator == 0:
        return 0.0

    return 2 * precision * recall / denominator


def load_yolo_metrics() -> dict:

    if not YOLO_CSV.is_file():
        return {"available": False, "error": "YOLO CSV not found"}

    df = pd.read_csv(YOLO_CSV)

    if df.empty:
        return {"available": False, "error": "YOLO CSV is empty"}

    row = df.iloc[-1]

    precision = safe_float(row.get("metrics/precision(B)"))
    recall = safe_float(row.get("metrics/recall(B)"))

    return {
        "available": True,
        "model": "YOLO26n",
        "epoch": int(row["epoch"]),
        "precision": precision,
        "recall": recall,
        "f1": calculate_f1(precision, recall),
        "map50": safe_float(row.get("metrics/mAP50(B)")),
        "map50_95": safe_float(
            row.get("metrics/mAP50-95(B)")
        ),
        "train_box_loss": safe_float(
            row.get("train/box_loss")
        ),
        "train_cls_loss": safe_float(
            row.get("train/cls_loss")
        ),
        "weights_path": str(
            ROOT / "results" / "yolo26"
            / "pcb_yolo26n_100e" / "weights" / "best.pt"
        ),
    }


def load_dfine_history() -> list[dict]:

    if not DFINE_LOG.is_file():
        return []

    history = []

    with DFINE_LOG.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                # Ignore an incomplete line while training writes the log.
                continue

            metrics = item.get("test_coco_eval_bbox")

            if not isinstance(metrics, list) or len(metrics) < 9:
                continue

            try:
                epoch = int(item["epoch"])

                history.append({
                    "epoch": epoch,
                    "train_loss": safe_float(
                        item.get("train_loss")
                    ),
                    "map50_95": safe_float(metrics[0]),
                    "map50": safe_float(metrics[1]),
                    "map75": safe_float(metrics[2]),
                    "ar100": safe_float(metrics[8]),
                    "train_lr": safe_float(
                        item.get("train_lr")
                    ),
                })

            except (KeyError, TypeError, ValueError):
                continue

    return sorted(
        history,
        key=lambda item: item["epoch"],
    )


def load_dfine_metrics() -> dict:

    history = load_dfine_history()

    if not history:
        return {
            "available": False,
            "error": "D-FINE log not found or no valid metrics",
            "history": [],
        }

    latest = history[-1]

    best_map = max(
        history,
        key=lambda item: item["map50_95"]
        if item["map50_95"] is not None else -1,
    )

    best_map50 = max(
        history,
        key=lambda item: item["map50"]
        if item["map50"] is not None else -1,
    )

    return {
        "available": True,
        "model": "D-FINE-n",
        "epoch": latest["epoch"],
        "train_loss": latest["train_loss"],
        "map50": latest["map50"],
        "map50_95": latest["map50_95"],
        "map75": latest["map75"],
        "ar100": latest["ar100"],
        "best_map50_95": best_map["map50_95"],
        "best_map50_95_epoch": best_map["epoch"],
        "best_map50": best_map50["map50"],
        "best_map50_epoch": best_map50["epoch"],
        "history": history,
        "weights_path": str(
            ROOT / "results" / "dfine"
            / "pcb_dfine_n_100e" / "best_stg1.pth"
        ),
    }


def load_comparison() -> dict:

    return {
        "YOLO26n": load_yolo_metrics(),
        "D-FINE-n": load_dfine_metrics(),
    }


def print_comparison() -> None:

    results = load_comparison()

    print("=" * 65)
    print("PCB-IND MODEL COMPARISON")
    print("=" * 65)

    for model_name, metrics in results.items():

        print(f"\n[{model_name}]")

        if not metrics["available"]:
            print(metrics["error"])
            continue

        print("Epoch:", metrics["epoch"])

        for key in [
            "precision",
            "recall",
            "f1",
            "map50",
            "map50_95",
            "map75",
            "ar100",
            "train_loss",
        ]:

            value = metrics.get(key)

            if value is not None:
                print(f"{key}: {value:.4f}")

        if model_name == "D-FINE-n":
            print(
                "Best mAP50:95:",
                metrics["best_map50_95"],
                "| Epoch:",
                metrics["best_map50_95_epoch"],
            )

    print("\n" + "=" * 65)
    print("Lưu ý: Chỉ so sánh trực tiếp khi cùng tập dữ liệu,")
    print("cùng cách đánh giá và các mô hình đã hoàn thành.")
    print("=" * 65)


if __name__ == "__main__":
    print_comparison()

def render_model_comparison():

    import streamlit as st

    results = load_comparison()

    yolo = results["YOLO26n"]
    dfine = results["D-FINE-n"]

    st.markdown(
        '<div class="section-title">01 / MODEL STATUS</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### YOLO26n")
        if yolo["available"]:
            st.success(f"Epoch {yolo['epoch']}/100")
            st.metric(
                "mAP@50",
                f"{yolo['map50'] * 100:.2f}%"
            )
            st.metric(
                "mAP@50:95",
                f"{yolo['map50_95'] * 100:.2f}%"
            )
            st.metric(
                "Precision",
                f"{yolo['precision'] * 100:.2f}%"
            )
            st.metric(
                "Recall",
                f"{yolo['recall'] * 100:.2f}%"
            )
            st.metric(
                "F1-score",
                f"{yolo['f1'] * 100:.2f}%"
            )
        else:
            st.warning(yolo["error"])

    with col2:
        st.markdown("### D-FINE-n")
        if dfine["available"]:
            st.info(f"Epoch {dfine['epoch']}/100")
            st.metric(
                "mAP@50",
                f"{dfine['map50'] * 100:.2f}%"
            )
            st.metric(
                "mAP@50:95",
                f"{dfine['map50_95'] * 100:.2f}%"
            )
            st.metric(
                "AR@100",
                f"{dfine['ar100'] * 100:.2f}%"
            )
            st.metric(
                "Best mAP@50:95",
                f"{dfine['best_map50_95'] * 100:.2f}%"
            )
            st.caption(
                f"Best checkpoint metric tại epoch "
                f"{dfine['best_map50_95_epoch']}"
            )
            st.caption(
                "Precision, Recall và F1 chưa được trích xuất "
                "từ log D-FINE hiện tại."
            )
        else:
            st.warning(dfine["error"])

    st.divider()

    st.markdown(
        '<div class="section-title">02 / MODEL METRICS COMPARISON</div>',
        unsafe_allow_html=True,
    )

    comparison_rows = [
        {
            "Metric": "Epoch",
            "YOLO26n": yolo.get("epoch"),
            "D-FINE-n": dfine.get("epoch"),
        },
        {
            "Metric": "Precision",
            "YOLO26n": (
                f"{yolo['precision']*100:.2f}%"
                if yolo.get("precision") is not None else "N/A"
            ),
            "D-FINE-n": "N/A",
        },
        {
            "Metric": "Recall",
            "YOLO26n": (
                f"{yolo['recall']*100:.2f}%"
                if yolo.get("recall") is not None else "N/A"
            ),
            "D-FINE-n": "N/A",
        },
        {
            "Metric": "F1-score",
            "YOLO26n": (
                f"{yolo['f1']*100:.2f}%"
                if yolo.get("f1") is not None else "N/A"
            ),
            "D-FINE-n": "N/A",
        },
        {
            "Metric": "mAP@50",
            "YOLO26n": (
                f"{yolo['map50']*100:.2f}%"
                if yolo.get("map50") is not None else "N/A"
            ),
            "D-FINE-n": (
                f"{dfine['map50']*100:.2f}%"
                if dfine.get("map50") is not None else "N/A"
            ),
        },
        {
            "Metric": "mAP@50:95",
            "YOLO26n": (
                f"{yolo['map50_95']*100:.2f}%"
                if yolo.get("map50_95") is not None else "N/A"
            ),
            "D-FINE-n": (
                f"{dfine['map50_95']*100:.2f}%"
                if dfine.get("map50_95") is not None else "N/A"
            ),
        },
    ]

    st.dataframe(
        pd.DataFrame(comparison_rows),
        use_container_width=True,
        hide_index=True,
    )

    st.warning(
        "Đây là snapshot tại các epoch hiện tại, chưa phải "
        "kết quả so sánh cuối cùng. Cần đánh giá hai mô hình "
        "trên cùng tập validation/test và cùng giao thức "
        "đánh giá trước khi kết luận."
    )

    st.divider()

    st.markdown(
        '<div class="section-title">03 / D-FINE TRAINING PROGRESS</div>',
        unsafe_allow_html=True,
    )

    history = dfine.get("history", [])

    if history:
        history_df = pd.DataFrame(history)

        history_df = history_df.set_index("epoch")

        st.markdown("**mAP progression**")

        st.line_chart(
            history_df[["map50", "map50_95"]],
            height=300,
        )

        st.markdown("**Training loss**")

        st.line_chart(
            history_df[["train_loss"]],
            height=220,
        )

        st.caption(
            "Biểu đồ tự cập nhật khi đọc lại log.txt "
            "sau mỗi lần làm mới trang."
        )
