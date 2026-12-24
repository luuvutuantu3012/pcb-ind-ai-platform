from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = Path(__file__).resolve().parents[1]

CLASSES_FILE = ROOT / "classes.json"
COMPARISON_DIR = ROOT / "results" / "comparison"
COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

UNIFIED_BENCHMARK_PATH = COMPARISON_DIR / "unified_benchmark.json"
COMPARISON_DB_PATH = COMPARISON_DIR / "comparisons.db"
COMPARISON_ASSETS_DIR = COMPARISON_DIR / "sessions"
COMPARISON_REPORTS_DIR = COMPARISON_DIR / "reports"
LEGACY_HISTORY_DB = ROOT / "results" / "inspection" / "history.db"

DFINE_DIR = ROOT / "external" / "DFINE"
DFINE_CONFIG = DFINE_DIR / "configs" / "dfine" / "custom" / "pcb_dfine_n_100e.yml"

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "YOLO26n": {
        "id": "YOLO26n",
        "name": "YOLO26n",
        "short_name": "YOLO26n",
        "family": "Ultralytics YOLO (CNN, End-to-End NMS-free)",
        "architecture": "YOLO26 Nano (CSP/C3k2 + E2E Head)",
        "framework": "Ultralytics / PyTorch",
        "accent_color": "#06b6d4",
        "accent_bg": "rgba(6, 182, 212, 0.14)",
        "weights_path": ROOT / "results" / "yolo26" / "pcb_yolo26n_opt_v2" / "weights" / "best.pt",
        "results_csv": ROOT / "results" / "yolo26" / "pcb_yolo26n_opt_v2" / "results.csv",
        "args_yaml": ROOT / "results" / "yolo26" / "pcb_yolo26n_opt_v2" / "args.yaml",
        "run_dir": ROOT / "results" / "yolo26" / "pcb_yolo26n_opt_v2",
        "test_dir": ROOT / "results" / "yolo26" / "pcb_yolo26n_test",
        "default_imgsz": 640,
        "target_epochs": 60,
        "description": "YOLO26n Opt V2 (fine-tune trên bộ dữ liệu tối ưu open & stain, AdamW + cos_lr, erasing=0.1, copy_paste=0.15).",
    },
    "YOLOv8n": {
        "id": "YOLOv8n",
        "name": "YOLOv8n",
        "short_name": "YOLOv8n",
        "family": "Ultralytics YOLO (CNN, Anchor-Free · Nano)",
        "architecture": "YOLOv8 Nano (CSPDarknet-n + C2f + PANet, 3.1M)",
        "framework": "Ultralytics / PyTorch",
        "accent_color": "#8b5cf6",
        "accent_bg": "rgba(139, 92, 246, 0.14)",
        "weights_path": ROOT / "results" / "yolov8" / "pcb_yolov8n_opt_v2" / "weights" / "best.pt",
        "results_csv": ROOT / "results" / "yolov8" / "pcb_yolov8n_opt_v2" / "results.csv",
        "args_yaml": ROOT / "results" / "yolov8" / "pcb_yolov8n_opt_v2" / "args.yaml",
        "run_dir": ROOT / "results" / "yolov8" / "pcb_yolov8n_opt_v2",
        "test_dir": None,
        "default_imgsz": 640,
        "target_epochs": 60,
        "description": "YOLOv8n Opt V2 (bản Nano 3.1M, tổng quát hóa TEST tốt: 72.87% mAP@50, Best F1 75.79%, ~104 FPS).",
    },
    "YOLOv8s": {
        "id": "YOLOv8s",
        "name": "YOLOv8s",
        "short_name": "YOLOv8s",
        "family": "Ultralytics YOLO (CNN, Anchor-Free · Small)",
        "architecture": "YOLOv8 Small (CSPDarknet-s + C2f + PANet, 11.1M)",
        "framework": "Ultralytics / PyTorch",
        "accent_color": "#ec4899",
        "accent_bg": "rgba(236, 72, 153, 0.14)",
        "weights_path": ROOT / "results" / "yolov8" / "pcb_yolov8s_opt_v2" / "weights" / "best.pt",
        "results_csv": ROOT / "results" / "yolov8" / "pcb_yolov8s_opt_v2" / "results.csv",
        "args_yaml": ROOT / "results" / "yolov8" / "pcb_yolov8s_opt_v2" / "args.yaml",
        "run_dir": ROOT / "results" / "yolov8" / "pcb_yolov8s_opt_v2",
        "test_dir": None,
        "default_imgsz": 640,
        "target_epochs": 100,
        "description": "YOLOv8s Opt V2 (bản Small 11.1M, đạt VAL cao 82.31% & stain +3.3% TEST, tốc độ ~115 FPS).",
    },
    "D-FINE-n": {
        "id": "D-FINE-n",
        "name": "D-FINE-n",
        "short_name": "D-FINE-n",
        "family": "DETR / Transformer (HGNetv2-B0 + Fine-grained Distribution)",
        "architecture": "D-FINE Nano (HGNetv2-B0 + HybridEncoder + 3-layer Decoder)",
        "framework": "PyTorch (D-FINE custom)",
        "accent_color": "#f59e0b",
        "accent_bg": "rgba(245, 158, 11, 0.14)",
        "weights_path": ROOT / "results" / "dfine" / "pcb_dfine_n_opt_v2" / "best_stg1.pth",
        "alt_weights_path": ROOT / "results" / "dfine" / "pcb_dfine_n_100e" / "best_stg2.pth",
        "log_txt": ROOT / "results" / "dfine" / "pcb_dfine_n_opt_v2" / "log.txt",
        "config_yaml": DFINE_CONFIG,
        "run_dir": ROOT / "results" / "dfine" / "pcb_dfine_n_opt_v2",
        "test_dir": None,
        "default_imgsz": 640,
        "target_epochs": 26,
        "description": "D-FINE-n Opt V2 (fine-tune batch=4, lr=0.0004 trên dữ liệu tối ưu open & stain, kiến trúc Transformer end-to-end).",
    },
}

MODEL_ORDER = ["YOLO26n", "YOLOv8n", "YOLOv8s", "D-FINE-n"]

CLASS_VI_MAP: dict[str, dict[str, str]] = {
    "mouse_bite": {"vi": "Gặm chuột (Khuyết mép)", "color": "#f43f5e"},
    "missing_copper": {"vi": "Thiếu đồng", "color": "#fb923c"},
    "scratch": {"vi": "Trầy xước", "color": "#facc15"},
    "spurious_copper": {"vi": "Thừa đồng", "color": "#4ade80"},
    "copper_burr": {"vi": "Ba via đồng", "color": "#22d3ee"},
    "stain": {"vi": "Vết bẩn / Ố", "color": "#818cf8"},
    "short": {"vi": "Chập mạch (Short)", "color": "#e879f9"},
    "open": {"vi": "Hở mạch (Open)", "color": "#f87171"},
}


def load_classes() -> list[dict[str, Any]]:
    if CLASSES_FILE.is_file():
        data = json.loads(CLASSES_FILE.read_text(encoding="utf-8"))
        out = []
        for item in data.get("classes", []):
            name = str(item["name"])
            meta = CLASS_VI_MAP.get(name, {"vi": name, "color": "#94a3b8"})
            out.append({
                "id": int(item["id"]),
                "name": name,
                "label_vi": meta["vi"],
                "color": meta["color"],
            })
        return out
    return [
        {"id": i, "name": k, "label_vi": v["vi"], "color": v["color"]}
        for i, (k, v) in enumerate(CLASS_VI_MAP.items())
    ]


PCB_CLASSES = load_classes()
CLASS_ID_TO_NAME = {c["id"]: c["name"] for c in PCB_CLASSES}
CLASS_NAME_TO_ID = {c["name"]: c["id"] for c in PCB_CLASSES}
