"""Fast experiment: Multi-View / Multi-Scale TTA + Weighted Boxes Fusion (WBF)
on the existing 3 trained Opt V2 models (YOLO26n, YOLOv8n, D-FINE-n) — ZERO retraining.

Evaluates on the exact same 478 TEST images (and optionally VAL) with `faster-coco-eval`:
  1. Single-model baseline (640, no TTA)
  2. Single-model + 4-view TTA (orig, hflip, vflip, rot180) + WBF (for YOLO also multi-scale 640+800)
  3. 3-Model WBF Ensemble (no TTA)
  4. 3-Model WBF Ensemble + TTA (also check with V1+V2 model soup if helpful)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web_compare.backend.benchmark import _coco_eval, _compute_pr_f1, _load_dfine_model
from web_compare.backend.config import MODEL_SPECS


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def weighted_boxes_fusion(
    boxes_list: list[list[list[float]]],
    scores_list: list[list[float]],
    labels_list: list[list[int]],
    weights: list[float],
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.01,
) -> tuple[list[list[float]], list[float], list[int]]:
    """Standard Weighted Boxes Fusion (Solovyev et al., 2021) with per-source dedup."""
    weight_sum = float(sum(weights))
    by_class: dict[int, list[tuple[np.ndarray, float, float, int]]] = {}

    for m_idx, (bxs, scrs, labs) in enumerate(zip(boxes_list, scores_list, labels_list)):
        w = float(weights[m_idx])
        for b, s, c in zip(bxs, scrs, labs):
            if s < skip_box_thr:
                continue
            by_class.setdefault(int(c), []).append((np.asarray(b, dtype=np.float64), float(s) * w, w, m_idx))

    out_boxes: list[list[float]] = []
    out_scores: list[float] = []
    out_labels: list[int] = []

    for cls_id, items in by_class.items():
        items.sort(key=lambda x: x[1], reverse=True)
        clusters: list[list[tuple[np.ndarray, float, float, int]]] = []
        cluster_sources: list[set[int]] = []
        weighted_boxes: list[np.ndarray] = []

        for box, ws, w, src_id in items:
            best_i = -1
            best_iou = iou_thr
            for idx, wb in enumerate(weighted_boxes):
                # Enforce at most 1 box per source (model/view) per cluster so DETR duplicate queries don't inflate score
                if src_id in cluster_sources[idx]:
                    continue
                v = _iou_xyxy(box, wb)
                if v > best_iou:
                    best_iou = v
                    best_i = idx
            if best_i >= 0:
                clusters[best_i].append((box, ws, w, src_id))
                cluster_sources[best_i].add(src_id)
                cl = clusters[best_i]
                tot_s = sum(x[1] for x in cl)
                weighted_boxes[best_i] = sum(x[0] * x[1] for x in cl) / max(tot_s, 1e-9)
            else:
                clusters.append([(box, ws, w, src_id)])
                cluster_sources.append({src_id})
                weighted_boxes.append(box.copy())

        for cl, wb in zip(clusters, weighted_boxes):
            fused_score = min(1.0, sum(x[1] for x in cl) / max(weight_sum, 1e-9))
            out_boxes.append(wb.tolist())
            out_scores.append(float(fused_score))
            out_labels.append(cls_id)

    order = np.argsort(-np.asarray(out_scores)) if out_scores else []
    return (
        [out_boxes[i] for i in order[:100]],
        [out_scores[i] for i in order[:100]],
        [out_labels[i] for i in order[:100]],
    )


def _apply_view(img: Image.Image, view: str) -> Image.Image:
    if view == "orig":
        return img
    if view == "hflip":
        return ImageOps.mirror(img)
    if view == "vflip":
        return ImageOps.flip(img)
    if view == "rot180":
        return img.transpose(Image.Transpose.ROTATE_180)
    raise ValueError(view)


def _invert_boxes(boxes: list[list[float]], view: str, w: int, h: int) -> list[list[float]]:
    if view == "orig":
        return boxes
    out = []
    for x1, y1, x2, y2 in boxes:
        if view == "hflip":
            out.append([w - x2, y1, w - x1, y2])
        elif view == "vflip":
            out.append([x1, h - y2, x2, h - y1])
        elif view == "rot180":
            out.append([w - x2, h - y2, w - x1, h - y1])
    return out


def _predict_yolo_view(model, img: Image.Image, view: str, imgsz: int, device: str):
    w, h = img.size
    v_img = _apply_view(img, view)
    res = model.predict(
        source=v_img,
        conf=0.001,
        iou=0.65,
        max_det=100,
        imgsz=imgsz,
        device=0 if device == "cuda" else "cpu",
        verbose=False,
    )[0]
    boxes, scores, labels = [], [], []
    if res.boxes is not None:
        for b in res.boxes:
            boxes.append([float(v) for v in b.xyxy[0].tolist()])
            scores.append(float(b.conf.item()))
            labels.append(int(b.cls.item()))
    boxes = _invert_boxes(boxes, view, w, h)
    return boxes, scores, labels


def _predict_dfine_view(model, tf, img: Image.Image, view: str, device: str):
    w, h = img.size
    v_img = _apply_view(img, view)
    x = tf(v_img).unsqueeze(0).to(device)
    sz = torch.tensor([[w, h]], device=device)
    with torch.inference_mode():
        labs, bxs, scrs = model(x, sz)
    boxes, scores, labels = [], [], []
    for c, b, s in zip(labs[0].tolist(), bxs[0].tolist(), scrs[0].tolist()):
        if s < 0.001:
            continue
        x1 = max(0.0, min(float(w), b[0]))
        y1 = max(0.0, min(float(h), b[1]))
        x2 = max(0.0, min(float(w), b[2]))
        y2 = max(0.0, min(float(h), b[3]))
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
            scores.append(float(s))
            labels.append(int(c))
    boxes = _invert_boxes(boxes, view, w, h)
    return boxes, scores, labels


def _evaluate_preds(
    name: str,
    ann_path: Path,
    gt_json: dict[str, Any],
    gt_by_img: dict[int, list[dict[str, Any]]],
    fused_by_img: dict[int, tuple[list[list[float]], list[float], list[int]]],
    elapsed_s: float,
) -> dict[str, Any]:
    coco_preds = []
    preds_by_img: dict[int, list[dict[str, Any]]] = {}
    for img_id, (bxs, scrs, labs) in fused_by_img.items():
        ip = []
        for b, s, c in zip(bxs, scrs, labs):
            x1, y1, x2, y2 = b
            if x2 <= x1 or y2 <= y1:
                continue
            p = {
                "image_id": img_id,
                "category_id": int(c),
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "score": round(float(s), 5),
            }
            coco_preds.append(p)
            ip.append(p)
        preds_by_img[img_id] = ip

    coco_m = _coco_eval(ann_path, coco_preds, gt_json)
    best_f1 = _compute_pr_f1(gt_by_img, preds_by_img, conf_thresh=0.25, iou_thresh=0.5)
    for th in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
        cur = _compute_pr_f1(gt_by_img, preds_by_img, conf_thresh=th, iou_thresh=0.5)
        if cur["f1"] > best_f1["f1"]:
            best_f1 = cur

    ms = (elapsed_s / max(1, len(gt_json["images"]))) * 1000.0
    per_cls = {c["class_name"]: round(c["ap50"] * 100, 1) for c in coco_m["per_class"]}
    print(
        f"{name:34s} | mAP50={coco_m['map50']*100:5.2f}% | mAP50:95={coco_m['map50_95']*100:5.2f}% | "
        f"BestF1={best_f1['f1']*100:5.2f}% (th={best_f1['conf_thresh']}) | {ms:5.1f}ms | "
        f"open={per_cls.get('open',0):4.1f} stain={per_cls.get('stain',0):4.1f}",
        flush=True,
    )
    return {
        "name": name,
        "map50": coco_m["map50"],
        "map50_95": coco_m["map50_95"],
        "map75": coco_m["map75"],
        "ar100": coco_m["ar100"],
        "best_f1": best_f1,
        "latency_ms": round(ms, 2),
        "per_class_ap50": per_cls,
    }


def main() -> None:
    from ultralytics import YOLO

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ann_path = ROOT / "COCO_DFINE/annotations/test.json"
    gt_json = json.loads(ann_path.read_text(encoding="utf-8"))
    images = gt_json["images"]
    img_root = ROOT / "COCO"
    gt_by_img: dict[int, list[dict[str, Any]]] = {int(im["id"]): [] for im in images}
    for ann in gt_json["annotations"]:
        gt_by_img[int(ann["image_id"])].append(ann)

    # Preload 478 small 300x300 images into RAM (~40MB) for fast multi-model eval
    pil_images: dict[int, Image.Image] = {}
    for im in images:
        with Image.open(img_root / im["file_name"]) as img:
            pil_images[int(im["id"])] = img.convert("RGB")

    # Load all 3 V2 models (and V1 YOLO26n as bonus comparison since V1 YOLO26n had higher val mAP50:95)
    m_y26 = YOLO(str(MODEL_SPECS["YOLO26n"]["weights_path"]))
    m_y8 = YOLO(str(MODEL_SPECS["YOLOv8n"]["weights_path"]))
    m_df, _ = _load_dfine_model(Path(MODEL_SPECS["D-FINE-n"]["weights_path"]), device)
    tf640 = T.Compose([T.Resize((640, 640)), T.ToTensor()])

    # Warm-up
    dummy = Image.new("RGB", (300, 300))
    _predict_yolo_view(m_y26, dummy, "orig", 640, device)
    _predict_yolo_view(m_y8, dummy, "orig", 640, device)
    _predict_dfine_view(m_df, tf640, dummy, "orig", device)

    views = ["orig", "hflip", "vflip", "rot180"]
    raw: dict[str, dict[int, list[tuple[list[list[float]], list[float], list[int]]]]] = {
        "y26_640": {},
        "y26_800": {},
        "y8_640": {},
        "y8_800": {},
        "df_640": {},
    }
    timings: dict[str, float] = {}

    # 1. Collect predictions across views & scales
    t0 = time.perf_counter()
    for iid, img in pil_images.items():
        raw["y26_640"][iid] = [_predict_yolo_view(m_y26, img, v, 640, device) for v in views]
    timings["y26_640_tta"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    for iid, img in pil_images.items():
        raw["y26_800"][iid] = [_predict_yolo_view(m_y26, img, v, 800, device) for v in ("orig", "hflip")]
    timings["y26_800_tta"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    for iid, img in pil_images.items():
        raw["y8_640"][iid] = [_predict_yolo_view(m_y8, img, v, 640, device) for v in views]
    timings["y8_640_tta"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    for iid, img in pil_images.items():
        raw["y8_800"][iid] = [_predict_yolo_view(m_y8, img, v, 800, device) for v in ("orig", "hflip")]
    timings["y8_800_tta"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    for iid, img in pil_images.items():
        # D-FINE only trained with hflip; keep orig + hflip so predictions stay calibrated
        raw["df_640"][iid] = [_predict_dfine_view(m_df, tf640, img, v, device) for v in ("orig", "hflip")]
    timings["df_640_tta"] = time.perf_counter() - t0

    print("\n" + "=" * 112)
    print(" KẾT QUẢ THỰC NGHIỆM MULTI-SCALE TTA + WEIGHTED BOXES FUSION (WBF) — TẬP TEST (478 ẢNH)")
    print("=" * 112)

    results = []

    def fuse_set(spec_fn, weights, iou_thr=0.55):
        out = {}
        for iid in pil_images:
            preds = spec_fn(iid)
            out[iid] = weighted_boxes_fusion(
                [p[0] for p in preds],
                [p[1] for p in preds],
                [p[2] for p in preds],
                weights=weights,
                iou_thr=iou_thr,
            )
        return out

    # Single models with TTA (4-view 640 + 2-view 800 for YOLO)
    results.append(_evaluate_preds(
        "YOLO26n V2 + Multi-Scale TTA",
        ann_path, gt_json, gt_by_img,
        fuse_set(lambda i: raw["y26_640"][i] + raw["y26_800"][i], [1.0, 1.0, 1.0, 1.0, 1.1, 1.1]),
        timings["y26_640_tta"] + timings["y26_800_tta"],
    ))
    results.append(_evaluate_preds(
        "YOLOv8n V2 + Multi-Scale TTA",
        ann_path, gt_json, gt_by_img,
        fuse_set(lambda i: raw["y8_640"][i] + raw["y8_800"][i], [1.0, 1.0, 1.0, 1.0, 1.1, 1.1]),
        timings["y8_640_tta"] + timings["y8_800_tta"],
    ))
    results.append(_evaluate_preds(
        "D-FINE-n V2 + 2-View TTA (HFlip)",
        ann_path, gt_json, gt_by_img,
        fuse_set(lambda i: raw["df_640"][i], [1.0, 1.0]),
        timings["df_640_tta"],
    ))

    # 3-Model WBF Ensemble (No TTA — fast!)
    results.append(_evaluate_preds(
        "Ensemble WBF (3 models, No TTA)",
        ann_path, gt_json, gt_by_img,
        fuse_set(lambda i: [raw["df_640"][i][0], raw["y8_640"][i][0], raw["y26_640"][i][0]], [1.4, 1.25, 0.85]),
        timings["df_640_tta"] / 2.0 + (timings["y8_640_tta"] + timings["y26_640_tta"]) / 4.0,
    ))

    # 3-Model WBF Ensemble + Multi-Scale TTA (Maximum accuracy without retraining!)
    results.append(_evaluate_preds(
        "Ensemble WBF (3 models + TTA)",
        ann_path, gt_json, gt_by_img,
        fuse_set(
            lambda i: raw["df_640"][i] + raw["y8_640"][i] + raw["y8_800"][i] + raw["y26_640"][i] + raw["y26_800"][i],
            [1.6] * 2 + [1.1] * 4 + [1.15] * 2 + [0.8] * 4 + [0.85] * 2,
            iou_thr=0.55,
        ),
        sum(timings.values()),
    ))

    # Also test best 2-model ensemble (D-FINE-n + YOLOv8n + TTA)
    results.append(_evaluate_preds(
        "Ensemble WBF (D-FINE+YOLOv8 + TTA)",
        ann_path, gt_json, gt_by_img,
        fuse_set(
            lambda i: raw["df_640"][i] + raw["y8_640"][i] + raw["y8_800"][i],
            [1.6] * 2 + [1.1] * 4 + [1.15] * 2,
            iou_thr=0.55,
        ),
        timings["df_640_tta"] + timings["y8_640_tta"] + timings["y8_800_tta"],
    ))

    out_path = ROOT / "results/comparison/tta_wbf_experiment.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved experiment results to: {out_path}")


if __name__ == "__main__":
    main()
