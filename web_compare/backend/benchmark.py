"""Unified COCO benchmark across all 3 real trained models (YOLO26n, YOLOv8n, D-FINE-n).

Evaluates all 3 models on the EXACT SAME COCO annotation files (val & test),
same input size (640x640), same GPU, and same `faster-coco-eval` metric protocol.
Also measures real inference latency (ms/img), FPS, parameter count, and weights size.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web_compare.backend.config import (  # noqa: E402
    CLASS_ID_TO_NAME,
    DFINE_CONFIG,
    DFINE_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    PCB_CLASSES,
    UNIFIED_BENCHMARK_PATH,
)


def _compute_pr_f1(
    gt_by_img: dict[int, list[dict[str, Any]]],
    preds_by_img: dict[int, list[dict[str, Any]]],
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.5,
) -> dict[str, float]:
    tp = fp = fn = 0
    for img_id, gts in gt_by_img.items():
        preds = [p for p in preds_by_img.get(img_id, []) if p["score"] >= conf_thresh]
        preds.sort(key=lambda x: x["score"], reverse=True)
        matched = set()
        for p in preds:
            px, py, pw, ph = p["bbox"]
            pb = (px, py, px + pw, py + ph)
            best_i = -1
            best_iou = 0.0
            for idx, g in enumerate(gts):
                if idx in matched or g["category_id"] != p["category_id"]:
                    continue
                gx, gy, gw, gh = g["bbox"]
                gb = (gx, gy, gx + gw, gy + gh)
                ix1, iy1 = max(pb[0], gb[0]), max(pb[1], gb[1])
                ix2, iy2 = min(pb[2], gb[2]), min(pb[3], gb[3])
                iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
                inter = iw * ih
                if inter <= 0:
                    continue
                union = pw * ph + gw * gh - inter
                v = inter / union if union > 0 else 0.0
                if v > best_iou:
                    best_iou = v
                    best_i = idx
            if best_i >= 0 and best_iou >= iou_thresh:
                matched.add(best_i)
                tp += 1
            else:
                fp += 1
        fn += len(gts) - len(matched)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "conf_thresh": conf_thresh,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _coco_eval(ann_path: Path, coco_preds: list[dict[str, Any]], gt_json: dict[str, Any]) -> dict[str, Any]:
    from faster_coco_eval import COCO, COCOeval_faster

    coco_gt = COCO(str(ann_path))
    if not coco_preds:
        return {
            "map50_95": 0.0,
            "map50": 0.0,
            "map75": 0.0,
            "map_small": 0.0,
            "map_medium": 0.0,
            "map_large": 0.0,
            "ar1": 0.0,
            "ar10": 0.0,
            "ar100": 0.0,
            "per_class": [],
        }

    coco_dt = coco_gt.loadRes(coco_preds)
    ev = COCOeval_faster(coco_gt, coco_dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    stats = ev.stats

    # Per-class AP50 and AP50:95 from precision tensor: [T, R, K, A, M]
    precisions = ev.eval["precision"]
    per_class = []
    for k, cls in enumerate(PCB_CLASSES):
        # AP@50:95 (area=all=0, maxDets=100=2)
        p_all = precisions[:, :, k, 0, 2]
        p_all = p_all[p_all > -1]
        ap50_95 = float(np.mean(p_all)) if p_all.size else 0.0
        # AP@50 (iouIdx=0)
        p_50 = precisions[0, :, k, 0, 2]
        p_50 = p_50[p_50 > -1]
        ap50 = float(np.mean(p_50)) if p_50.size else 0.0
        # AP@75 (iouIdx=5)
        p_75 = precisions[5, :, k, 0, 2]
        p_75 = p_75[p_75 > -1]
        ap75 = float(np.mean(p_75)) if p_75.size else 0.0
        gt_count = sum(1 for a in gt_json["annotations"] if int(a["category_id"]) == cls["id"])
        per_class.append({
            "class_id": cls["id"],
            "class_name": cls["name"],
            "label_vi": cls["label_vi"],
            "gt_count": gt_count,
            "ap50": round(ap50, 4),
            "ap50_95": round(ap50_95, 4),
            "ap75": round(ap75, 4),
        })

    return {
        "map50_95": round(float(stats[0]), 4),
        "map50": round(float(stats[1]), 4),
        "map75": round(float(stats[2]), 4),
        "map_small": round(float(max(0.0, stats[3])), 4),
        "map_medium": round(float(max(0.0, stats[4])), 4),
        "map_large": round(float(max(0.0, stats[5])), 4),
        "ar1": round(float(stats[6]), 4),
        "ar10": round(float(stats[7]), 4),
        "ar100": round(float(stats[8]), 4),
        "per_class": per_class,
    }


def _eval_yolo(model_id: str, split: str, ann_path: Path, gt_json: dict[str, Any], device: str) -> dict[str, Any]:
    from ultralytics import YOLO

    spec = MODEL_SPECS[model_id]
    weights = Path(spec["weights_path"])
    model = YOLO(str(weights))
    n_params = sum(p.numel() for p in model.model.parameters())

    images = gt_json["images"]
    img_root = ROOT / "COCO"
    gt_by_img: dict[int, list[dict[str, Any]]] = {int(im["id"]): [] for im in images}
    for ann in gt_json["annotations"]:
        gt_by_img[int(ann["image_id"])].append(ann)

    # Warm-up
    dummy = Image.new("RGB", (640, 640), (128, 128, 128))
    for _ in range(5):
        model.predict(source=dummy, conf=0.001, iou=0.65, imgsz=640, device=0 if device == "cuda" else "cpu", verbose=False)

    coco_preds: list[dict[str, Any]] = []
    preds_by_img: dict[int, list[dict[str, Any]]] = {}
    times_ms: list[float] = []

    for im_info in images:
        img_id = int(im_info["id"])
        img_path = img_root / im_info["file_name"]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = model.predict(
            source=rgb,
            conf=0.001,
            iou=0.65,
            max_det=100,
            imgsz=640,
            device=0 if device == "cuda" else "cpu",
            verbose=False,
        )
        if device == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

        img_preds = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                pred = {
                    "image_id": img_id,
                    "category_id": int(box.cls.item()),
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    "score": round(float(box.conf.item()), 5),
                }
                coco_preds.append(pred)
                img_preds.append(pred)
        preds_by_img[img_id] = img_preds

    coco_metrics = _coco_eval(ann_path, coco_preds, gt_json)
    pr25 = _compute_pr_f1(gt_by_img, preds_by_img, conf_thresh=0.25, iou_thresh=0.5)
    # Find best F1 threshold
    best_f1 = pr25
    for th in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
        cur = _compute_pr_f1(gt_by_img, preds_by_img, conf_thresh=th, iou_thresh=0.5)
        if cur["f1"] > best_f1["f1"]:
            best_f1 = cur

    # Trim first 3 warmup outliers
    steady = times_ms[3:] if len(times_ms) > 10 else times_ms
    mean_ms = float(np.mean(steady))
    p95_ms = float(np.percentile(steady, 95))

    return {
        "model_id": model_id,
        "split": split,
        "weights_file": weights.name,
        "weights_size_mb": round(weights.stat().st_size / (1024 * 1024), 2),
        "n_parameters": int(n_params),
        "num_images": len(images),
        "num_gt_boxes": len(gt_json["annotations"]),
        "latency_ms_mean": round(mean_ms, 2),
        "latency_ms_p95": round(p95_ms, 2),
        "fps": round(1000.0 / mean_ms, 1) if mean_ms > 0 else 0.0,
        "metrics_conf_025": pr25,
        "metrics_best_f1": best_f1,
        **coco_metrics,
    }


def _load_dfine_model(weights_path: Path, device: str):
    dfine_root = str(DFINE_DIR)
    if dfine_root not in sys.path:
        sys.path.insert(0, dfine_root)
    prev_cwd = Path.cwd()
    try:
        os.chdir(str(ROOT))
        # Ensure D-FINE's src package takes precedence
        for k in list(sys.modules.keys()):
            if k == "src" or k.startswith("src."):
                if "DFINE" not in getattr(sys.modules[k], "__file__", ""):
                    del sys.modules[k]
        from src.core import YAMLConfig  # type: ignore

        cfg = YAMLConfig(str(DFINE_CONFIG), resume=str(weights_path))
        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        state = ckpt["ema"]["module"] if ("ema" in ckpt and ckpt["ema"] is not None) else ckpt["model"]
        cfg.model.load_state_dict(state)

        class Deploy(torch.nn.Module):
            def __init__(self, m, pp):
                super().__init__()
                self.model = m.deploy()
                self.postprocessor = pp.deploy()

            def forward(self, x, sz):
                return self.postprocessor(self.model(x), sz)

        n_params = sum(p.numel() for p in cfg.model.parameters())
        model = Deploy(cfg.model, cfg.postprocessor).to(device)
        model.eval()
        return model, n_params
    finally:
        os.chdir(str(prev_cwd))


def _eval_dfine(split: str, ann_path: Path, gt_json: dict[str, Any], device: str) -> dict[str, Any]:
    spec = MODEL_SPECS["D-FINE-n"]
    w2 = Path(spec["weights_path"])
    w1 = Path(spec["alt_weights_path"])
    # Prefer best_stg2.pth if it exists
    weights = w2 if w2.is_file() else w1
    model, n_params = _load_dfine_model(weights, device)
    tf = T.Compose([T.Resize((640, 640)), T.ToTensor()])

    images = gt_json["images"]
    img_root = ROOT / "COCO"
    gt_by_img: dict[int, list[dict[str, Any]]] = {int(im["id"]): [] for im in images}
    for ann in gt_json["annotations"]:
        gt_by_img[int(ann["image_id"])].append(ann)

    # Warm-up
    with torch.inference_mode():
        dummy_x = torch.zeros((1, 3, 640, 640), device=device)
        dummy_sz = torch.tensor([[300, 300]], device=device)
        for _ in range(5):
            _ = model(dummy_x, dummy_sz)

    coco_preds: list[dict[str, Any]] = []
    preds_by_img: dict[int, list[dict[str, Any]]] = {}
    times_ms: list[float] = []

    for im_info in images:
        img_id = int(im_info["id"])
        img_path = img_root / im_info["file_name"]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        w, h = rgb.size
        x = tf(rgb).unsqueeze(0).to(device)
        sz = torch.tensor([[w, h]], device=device)

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            labels, boxes, scores = model(x, sz)
        if device == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

        img_preds = []
        scr = scores[0].tolist()
        lab = labels[0].tolist()
        bxs = boxes[0].tolist()
        for c, b, s in zip(lab, bxs, scr):
            if s < 0.001:
                continue
            x1, y1, x2, y2 = b
            x1 = max(0.0, min(float(w), x1))
            y1 = max(0.0, min(float(h), y1))
            x2 = max(0.0, min(float(w), x2))
            y2 = max(0.0, min(float(h), y2))
            if x2 <= x1 or y2 <= y1:
                continue
            pred = {
                "image_id": img_id,
                "category_id": int(c),
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "score": round(float(s), 5),
            }
            coco_preds.append(pred)
            img_preds.append(pred)
        # Keep top 100 per image
        img_preds.sort(key=lambda p: p["score"], reverse=True)
        preds_by_img[img_id] = img_preds[:100]

    coco_metrics = _coco_eval(ann_path, coco_preds, gt_json)
    pr25 = _compute_pr_f1(gt_by_img, preds_by_img, conf_thresh=0.25, iou_thresh=0.5)
    best_f1 = pr25
    for th in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
        cur = _compute_pr_f1(gt_by_img, preds_by_img, conf_thresh=th, iou_thresh=0.5)
        if cur["f1"] > best_f1["f1"]:
            best_f1 = cur

    steady = times_ms[3:] if len(times_ms) > 10 else times_ms
    mean_ms = float(np.mean(steady))
    p95_ms = float(np.percentile(steady, 95))

    return {
        "model_id": "D-FINE-n",
        "split": split,
        "weights_file": weights.name,
        "weights_size_mb": round(weights.stat().st_size / (1024 * 1024), 2),
        "n_parameters": int(n_params),
        "num_images": len(images),
        "num_gt_boxes": len(gt_json["annotations"]),
        "latency_ms_mean": round(mean_ms, 2),
        "latency_ms_p95": round(p95_ms, 2),
        "fps": round(1000.0 / mean_ms, 1) if mean_ms > 0 else 0.0,
        "metrics_conf_025": pr25,
        "metrics_best_f1": best_f1,
        **coco_metrics,
    }


def run_unified_benchmark(splits: tuple[str, ...] = ("test", "val"), progress_cb=None) -> dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    result: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "protocol": "Unified COCO Evaluation (faster-coco-eval, 640x640, max_det=100, conf>=0.001)",
        "device": device,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "dataset": "PCB-IND v4",
        "splits": {},
    }

    total_steps = len(splits) * len(MODEL_ORDER)
    done = 0

    for split in splits:
        ann_path = ROOT / "COCO_DFINE" / "annotations" / f"{split}.json"
        if not ann_path.is_file():
            continue
        gt_json = json.loads(ann_path.read_text(encoding="utf-8"))
        split_res: dict[str, Any] = {}
        for model_id in MODEL_ORDER:
            msg = f"Đánh giá {model_id} trên tập {split.upper()} ({len(gt_json['images'])} ảnh)..."
            print(msg, flush=True)
            if progress_cb:
                progress_cb(done / total_steps, msg)
            if model_id in ("YOLO26n", "YOLOv8s", "YOLOv8n"):
                split_res[model_id] = _eval_yolo(model_id, split, ann_path, gt_json, device)
            else:
                split_res[model_id] = _eval_dfine(split, ann_path, gt_json, device)
            m = split_res[model_id]
            print(
                f"  -> {model_id} [{split}] mAP50={m['map50']:.4f} mAP50:95={m['map50_95']:.4f} "
                f"F1@0.25={m['metrics_conf_025']['f1']:.4f} bestF1={m['metrics_best_f1']['f1']:.4f} "
                f"latency={m['latency_ms_mean']:.2f}ms ({m['fps']:.1f} FPS)",
                flush=True,
            )
            done += 1
        result["splits"][split] = split_res

    if progress_cb:
        progress_cb(1.0, "Hoàn tất benchmark hợp nhất!")

    UNIFIED_BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    UNIFIED_BENCHMARK_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved unified benchmark to: {UNIFIED_BENCHMARK_PATH}", flush=True)
    return result


if __name__ == "__main__":
    run_unified_benchmark(("test", "val"))
