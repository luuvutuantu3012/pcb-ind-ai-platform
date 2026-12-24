"""Compute Ensemble WBF metrics on both TEST and VAL splits and embed into unified_benchmark.json."""

from __future__ import annotations

import json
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

from web_compare.backend.benchmark import _coco_eval, _compute_pr_f1, _load_dfine_model
from web_compare.backend.config import MODEL_ORDER, MODEL_SPECS, UNIFIED_BENCHMARK_PATH
from web_compare.backend.wbf import weighted_boxes_fusion

# Validated optimal weights for 4 Opt V2 models (D-FINE-n + YOLOv8n + YOLOv8s + YOLO26n)
WBF_WEIGHTS = {
    "D-FINE-n": 1.40,
    "YOLOv8n": 1.25,
    "YOLOv8s": 0.90,
    "YOLO26n": 0.85,
}


def eval_ensemble_wbf_on_split(
    split: str,
    m_y26,
    m_y8n,
    m_y8s,
    m_df,
    device: str,
) -> dict[str, Any]:
    ann_path = ROOT / "COCO_DFINE" / "annotations" / f"{split}.json"
    gt_json = json.loads(ann_path.read_text(encoding="utf-8"))
    images = gt_json["images"]
    img_root = ROOT / "COCO"
    gt_by_img: dict[int, list[dict[str, Any]]] = {int(im["id"]): [] for im in images}
    for ann in gt_json["annotations"]:
        gt_by_img[int(ann["image_id"])].append(ann)

    tf640 = T.Compose([T.Resize((640, 640)), T.ToTensor()])
    coco_preds: list[dict[str, Any]] = []
    preds_by_img: dict[int, list[dict[str, Any]]] = {}
    times_ms: list[float] = []

    def _run_yolo(m, rgb):
        r = m.predict(source=rgb, conf=0.001, iou=0.65, max_det=100, imgsz=640, device=0 if device == "cuda" else "cpu", verbose=False)[0]
        bxs, scrs, labs = [], [], []
        if r.boxes is not None:
            for b in r.boxes:
                bxs.append([float(v) for v in b.xyxy[0].tolist()])
                scrs.append(float(b.conf.item()))
                labs.append(int(b.cls.item()))
        return bxs, scrs, labs

    for im_info in images:
        img_id = int(im_info["id"])
        with Image.open(img_root / im_info["file_name"]) as im:
            rgb = im.convert("RGB")
        w, h = rgb.size

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        b26, s26, l26 = _run_yolo(m_y26, rgb)
        b8n, s8n, l8n = _run_yolo(m_y8n, rgb)
        b8s, s8s, l8s = _run_yolo(m_y8s, rgb)

        # D-FINE-n
        x = tf640(rgb).unsqueeze(0).to(device)
        sz = torch.tensor([[w, h]], device=device)
        with torch.inference_mode():
            labs, bxs, scrs = m_df(x, sz)
        bdf, sdf, ldf = [], [], []
        for c, b, s in zip(labs[0].tolist(), bxs[0].tolist(), scrs[0].tolist()):
            if s < 0.001:
                continue
            x1, y1 = max(0.0, min(float(w), b[0])), max(0.0, min(float(h), b[1]))
            x2, y2 = max(0.0, min(float(w), b[2])), max(0.0, min(float(h), b[3]))
            if x2 > x1 and y2 > y1:
                bdf.append([x1, y1, x2, y2])
                sdf.append(float(s))
                ldf.append(int(c))

        fused = weighted_boxes_fusion(
            boxes_list=[bdf, b8n, b8s, b26],
            scores_list=[sdf, s8n, s8s, s26],
            labels_list=[ldf, l8n, l8s, l26],
            weights=[
                WBF_WEIGHTS["D-FINE-n"],
                WBF_WEIGHTS["YOLOv8n"],
                WBF_WEIGHTS["YOLOv8s"],
                WBF_WEIGHTS["YOLO26n"],
            ],
            source_names=["D-FINE-n", "YOLOv8n", "YOLOv8s", "YOLO26n"],
            iou_thr=0.55,
            skip_box_thr=0.01,
            max_det=100,
        )

        if device == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

        ip = []
        for d in fused:
            x1, y1, x2, y2 = d["bbox"]
            if x2 <= x1 or y2 <= y1:
                continue
            p = {
                "image_id": img_id,
                "category_id": int(d["class_id"]),
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "score": round(float(d["confidence"]), 5),
            }
            coco_preds.append(p)
            ip.append(p)
        preds_by_img[img_id] = ip

    coco_m = _coco_eval(ann_path, coco_preds, gt_json)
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
        "model_id": "Ensemble-WBF",
        "split": split,
        "weights_file": "D-FINE-n(1.40) + YOLOv8n(1.25) + YOLOv8s(0.90) + YOLO26n(0.85)",
        "weights_size_mb": round(
            sum(Path(MODEL_SPECS[m]["weights_path"]).stat().st_size for m in MODEL_ORDER) / (1024 * 1024),
            2,
        ),
        "n_parameters": 2537288 + 3134408 + 11128680 + 3741262,
        "num_images": len(images),
        "num_gt_boxes": len(gt_json["annotations"]),
        "latency_ms_mean": round(mean_ms, 2),
        "latency_ms_p95": round(p95_ms, 2),
        "fps": round(1000.0 / mean_ms, 1) if mean_ms > 0 else 0.0,
        "metrics_conf_025": pr25,
        "metrics_best_f1": best_f1,
        **coco_m,
    }


def main() -> None:
    from ultralytics import YOLO

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bench = json.loads(UNIFIED_BENCHMARK_PATH.read_text(encoding="utf-8"))

    m_y26 = YOLO(str(MODEL_SPECS["YOLO26n"]["weights_path"]))
    m_y8n = YOLO(str(MODEL_SPECS["YOLOv8n"]["weights_path"]))
    m_y8s = YOLO(str(MODEL_SPECS["YOLOv8s"]["weights_path"]))
    m_df, _ = _load_dfine_model(Path(MODEL_SPECS["D-FINE-n"]["weights_path"]), device)

    # Warm-up
    dummy = Image.new("RGB", (640, 640))
    m_y26.predict(source=dummy, conf=0.25, imgsz=640, device=0 if device == "cuda" else "cpu", verbose=False)
    m_y8n.predict(source=dummy, conf=0.25, imgsz=640, device=0 if device == "cuda" else "cpu", verbose=False)
    m_y8s.predict(source=dummy, conf=0.25, imgsz=640, device=0 if device == "cuda" else "cpu", verbose=False)
    with torch.inference_mode():
        _ = m_df(torch.zeros((1, 3, 640, 640), device=device), torch.tensor([[300, 300]], device=device))

    bench.setdefault("ensemble_wbf", {})
    for split in ("test", "val"):
        print(f"Đánh giá Ensemble WBF (4 mô hình) trên tập {split.upper()}...", flush=True)
        res = eval_ensemble_wbf_on_split(split, m_y26, m_y8n, m_y8s, m_df, device)
        bench["ensemble_wbf"][split] = res
        print(
            f"  -> Ensemble-WBF [{split}] mAP50={res['map50']*100:.2f}% mAP50:95={res['map50_95']*100:.2f}% "
            f"BestF1={res['metrics_best_f1']['f1']*100:.2f}% latency={res['latency_ms_mean']:.2f}ms ({res['fps']} FPS)",
            flush=True,
        )

    bench["ensemble_updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    UNIFIED_BENCHMARK_PATH.write_text(json.dumps(bench, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Updated {UNIFIED_BENCHMARK_PATH} with Ensemble-WBF metrics.")


if __name__ == "__main__":
    main()
