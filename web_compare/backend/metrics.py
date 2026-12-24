from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from .config import MODEL_ORDER, MODEL_SPECS, UNIFIED_BENCHMARK_PATH


def _safe_float(v: Any) -> float | None:
    try:
        f = float(v)
        return round(f, 6) if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _f1(p: float | None, r: float | None) -> float | None:
    if p is None or r is None:
        return None
    d = p + r
    return round(2 * p * r / d, 6) if d > 0 else 0.0


def load_yolo_training(model_id: str) -> dict[str, Any]:
    spec = MODEL_SPECS[model_id]
    csv_path: Path = spec["results_csv"]
    weights_path: Path = spec["weights_path"]
    if not csv_path.is_file():
        return {"available": False, "model": model_id, "error": f"Không tìm thấy {csv_path.name}", "history": []}

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    if df.empty:
        return {"available": False, "model": model_id, "error": "File results.csv rỗng", "history": []}

    history = []
    for _, row in df.iterrows():
        p = _safe_float(row.get("metrics/precision(B)"))
        r = _safe_float(row.get("metrics/recall(B)"))
        train_box = _safe_float(row.get("train/box_loss"))
        train_cls = _safe_float(row.get("train/cls_loss"))
        train_extra = _safe_float(row.get("train/l1_loss")) if "train/l1_loss" in df.columns else _safe_float(row.get("train/dfl_loss"))
        val_box = _safe_float(row.get("val/box_loss"))
        val_cls = _safe_float(row.get("val/cls_loss"))
        val_extra = _safe_float(row.get("val/l1_loss")) if "val/l1_loss" in df.columns else _safe_float(row.get("val/dfl_loss"))
        total_train_loss = None
        if train_box is not None and train_cls is not None:
            total_train_loss = round(train_box + train_cls + (train_extra or 0.0), 5)
        total_val_loss = None
        if val_box is not None and val_cls is not None:
            total_val_loss = round(val_box + val_cls + (val_extra or 0.0), 5)

        history.append({
            "epoch": int(row["epoch"]),
            "time_s": _safe_float(row.get("time")),
            "precision": p,
            "recall": r,
            "f1": _f1(p, r),
            "map50": _safe_float(row.get("metrics/mAP50(B)")),
            "map50_95": _safe_float(row.get("metrics/mAP50-95(B)")),
            "train_loss": total_train_loss,
            "train_box_loss": train_box,
            "train_cls_loss": train_cls,
            "val_loss": total_val_loss,
            "val_box_loss": val_box,
            "val_cls_loss": val_cls,
            "lr": _safe_float(row.get("lr/pg0")),
        })

    best_row = max(history, key=lambda x: x["map50_95"] if x["map50_95"] is not None else -1)
    best50_row = max(history, key=lambda x: x["map50"] if x["map50"] is not None else -1)
    last_row = history[-1]
    size_mb = round(weights_path.stat().st_size / (1024 * 1024), 2) if weights_path.is_file() else None

    return {
        "available": True,
        "model": model_id,
        "epochs_completed": len(history),
        "max_epoch": last_row["epoch"],
        "target_epochs": spec["target_epochs"],
        "status": "completed" if len(history) >= spec["target_epochs"] else "early_stopped",
        "training_time_s": last_row.get("time_s"),
        "weights_size_mb": size_mb,
        "weights_exists": weights_path.is_file(),
        "best_epoch": best_row["epoch"],
        "best_map50_95": best_row["map50_95"],
        "best_map50": best50_row["map50"],
        "best_map50_epoch": best50_row["epoch"],
        "at_best": {
            "epoch": best_row["epoch"],
            "map50": best_row["map50"],
            "map50_95": best_row["map50_95"],
            "precision": best_row["precision"],
            "recall": best_row["recall"],
            "f1": best_row["f1"],
        },
        "latest": last_row,
        "history": history,
    }


def load_dfine_training() -> dict[str, Any]:
    spec = MODEL_SPECS["D-FINE-n"]
    log_path: Path = spec["log_txt"]
    weights_path: Path = spec["weights_path"]
    if not log_path.is_file():
        return {"available": False, "model": "D-FINE-n", "error": "Không tìm thấy log.txt", "history": []}

    history = []
    n_params = None
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            metrics = item.get("test_coco_eval_bbox")
            if not isinstance(metrics, list) or len(metrics) < 9:
                continue
            if n_params is None and item.get("n_parameters"):
                n_params = int(item["n_parameters"])
            history.append({
                "epoch": int(item["epoch"]) + 1,  # 1-indexed to align with YOLO curves
                "raw_epoch": int(item["epoch"]),
                "map50_95": _safe_float(metrics[0]),
                "map50": _safe_float(metrics[1]),
                "map75": _safe_float(metrics[2]),
                "map_small": _safe_float(metrics[3]),
                "map_medium": _safe_float(metrics[4]),
                "map_large": _safe_float(metrics[5]),
                "ar100": _safe_float(metrics[8]),
                "train_loss": _safe_float(item.get("train_loss")),
                "train_box_loss": _safe_float(item.get("train_loss_bbox")),
                "train_cls_loss": _safe_float(item.get("train_loss_vfl")),
                "train_giou_loss": _safe_float(item.get("train_loss_giou")),
                "lr": _safe_float(item.get("train_lr")),
            })

    history.sort(key=lambda x: x["epoch"])
    if not history:
        return {"available": False, "model": "D-FINE-n", "error": "Không có dữ liệu hợp lệ trong log.txt", "history": []}

    best_row = max(history, key=lambda x: x["map50_95"] if x["map50_95"] is not None else -1)
    best50_row = max(history, key=lambda x: x["map50"] if x["map50"] is not None else -1)
    last_row = history[-1]
    size_mb = round(weights_path.stat().st_size / (1024 * 1024), 2) if weights_path.is_file() else None

    return {
        "available": True,
        "model": "D-FINE-n",
        "epochs_completed": len(history),
        "max_epoch": last_row["epoch"],
        "target_epochs": spec["target_epochs"],
        "status": "completed",
        "training_time_s": None,
        "n_parameters": n_params,
        "weights_size_mb": size_mb,
        "weights_exists": weights_path.is_file(),
        "best_epoch": best_row["epoch"],
        "best_map50_95": best_row["map50_95"],
        "best_map50": best50_row["map50"],
        "best_map50_epoch": best50_row["epoch"],
        "at_best": {
            "epoch": best_row["epoch"],
            "map50": best_row["map50"],
            "map50_95": best_row["map50_95"],
            "map75": best_row["map75"],
            "ar100": best_row["ar100"],
        },
        "latest": last_row,
        "history": history,
    }


def load_all_training() -> dict[str, dict[str, Any]]:
    return {
        "YOLO26n": load_yolo_training("YOLO26n"),
        "YOLOv8n": load_yolo_training("YOLOv8n"),
        "YOLOv8s": load_yolo_training("YOLOv8s"),
        "D-FINE-n": load_dfine_training(),
    }


def load_unified_benchmark() -> dict[str, Any] | None:
    if not UNIFIED_BENCHMARK_PATH.is_file():
        return None
    try:
        return json.loads(UNIFIED_BENCHMARK_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def list_plot_artifacts() -> dict[str, list[dict[str, str]]]:
    artifacts: dict[str, list[dict[str, str]]] = {}
    candidate_files = [
        ("confusion_matrix_normalized.svg", "Confusion Matrix (Normalized)"),
        ("confusion_matrix.svg", "Confusion Matrix"),
        ("BoxPR_curve.svg", "Precision-Recall Curve"),
        ("BoxF1_curve.svg", "F1-Confidence Curve"),
        ("BoxP_curve.svg", "Precision-Confidence Curve"),
        ("BoxR_curve.svg", "Recall-Confidence Curve"),
        ("results.svg", "Training Summary Curves"),
    ]
    for model_id in MODEL_ORDER:
        spec = MODEL_SPECS[model_id]
        items = []
        run_dir: Path = spec["run_dir"]
        test_dir: Path | None = spec.get("test_dir")
        if test_dir and test_dir.is_dir():
            for fname, label in candidate_files:
                if (test_dir / fname).is_file():
                    items.append({
                        "key": f"test_{fname}",
                        "label": f"[TEST] {label}",
                        "split": "test",
                        "url": f"/api/artifacts/{model_id}/test/{fname}",
                    })
        if run_dir.is_dir():
            for fname, label in candidate_files:
                if (run_dir / fname).is_file():
                    items.append({
                        "key": f"val_{fname}",
                        "label": f"[VAL] {label}",
                        "split": "val",
                        "url": f"/api/artifacts/{model_id}/val/{fname}",
                    })
        artifacts[model_id] = items
    return artifacts
