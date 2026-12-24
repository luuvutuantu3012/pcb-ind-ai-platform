from __future__ import annotations

import hashlib
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

from .config import (
    CLASS_ID_TO_NAME,
    DFINE_CONFIG,
    DFINE_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    PCB_CLASSES,
)


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _empty_counts() -> dict[str, int]:
    return {c["name"]: 0 for c in PCB_CLASSES}


def _summarize_detections(detections: list[dict[str, Any]], width: int, height: int) -> dict[str, Any]:
    counts = _empty_counts()
    for det in detections:
        name = det["class_name"]
        counts[name] = counts.get(name, 0) + 1
    avg_conf = (
        round(sum(d["confidence"] for d in detections) / len(detections), 4)
        if detections
        else 0.0
    )
    max_conf = max((d["confidence"] for d in detections), default=0.0)
    return {
        "total_detections": len(detections),
        "defect_types": sum(1 for v in counts.values() if v > 0),
        "avg_confidence": avg_conf,
        "max_confidence": round(max_conf, 4),
        "image_width": width,
        "image_height": height,
        "counts": counts,
    }


class _DFINEDeployWrapper(nn.Module):
    def __init__(self, model: nn.Module, postprocessor: nn.Module) -> None:
        super().__init__()
        self.model = model.deploy()
        self.postprocessor = postprocessor.deploy()

    def forward(self, images: torch.Tensor, orig_target_sizes: torch.Tensor):
        outputs = self.model(images)
        return self.postprocessor(outputs, orig_target_sizes)


class ModelManager:
    """Lazy thread-safe loader and unified predictor for YOLO26n, YOLOv8n, and D-FINE-n."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._models: dict[str, Any] = {}
        self._errors: dict[str, str] = {}
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._dfine_transform = T.Compose([
            T.Resize((640, 640)),
            T.ToTensor(),
        ])
        self._dfine_weights_override: Path | None = None

    @property
    def device(self) -> str:
        return self._device

    def status(self) -> dict[str, Any]:
        cuda_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        out = {}
        for mid in MODEL_ORDER:
            spec = MODEL_SPECS[mid]
            out[mid] = {
                "loaded": mid in self._models,
                "weights_exists": Path(spec["weights_path"]).is_file(),
                "error": self._errors.get(mid),
                "device": self._device,
            }
        return {
            "device": self._device,
            "gpu_name": cuda_name,
            "cuda_available": torch.cuda.is_available(),
            "torch_version": torch.__version__,
            "models": out,
        }

    def _load_yolo(self, model_id: str) -> Any:
        from ultralytics import YOLO

        spec = MODEL_SPECS[model_id]
        weights_path = Path(spec["weights_path"])
        if not weights_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy weights: {weights_path}")
        model = YOLO(str(weights_path))
        # Warm-up dummy tensor to stabilize latency measurement
        dummy = Image.new("RGB", (640, 640), (128, 128, 128))
        model.predict(
            source=dummy,
            conf=0.25,
            iou=0.45,
            imgsz=640,
            device=0 if self._device == "cuda" else "cpu",
            verbose=False,
        )
        return model

    def _load_dfine(self, weights_path: Path | None = None) -> _DFINEDeployWrapper:
        import os

        spec = MODEL_SPECS["D-FINE-n"]
        ckpt_path = weights_path or self._dfine_weights_override or Path(spec["weights_path"])
        if not ckpt_path.is_file():
            alt = Path(spec.get("alt_weights_path", ""))
            if alt.is_file():
                ckpt_path = alt
            else:
                raise FileNotFoundError(f"Không tìm thấy weights D-FINE: {ckpt_path}")

        dfine_root = str(DFINE_DIR)
        if dfine_root not in sys.path:
            sys.path.insert(0, dfine_root)

        # Temporarily chdir to project root because pcb_ind_detection.yml uses relative paths
        prev_cwd = Path.cwd()
        try:
            os.chdir(str(DFINE_DIR.parents[1]))
            # Avoid namespace clash with project's own `src` package
            loaded_src_modules = {
                k: v for k, v in sys.modules.items() if k == "src" or k.startswith("src.")
            }
            for k in list(loaded_src_modules.keys()):
                if "DFINE" not in getattr(loaded_src_modules[k], "__file__", ""):
                    del sys.modules[k]
            from src.core import YAMLConfig  # type: ignore

            cfg = YAMLConfig(str(DFINE_CONFIG), resume=str(ckpt_path))
            if "HGNetv2" in cfg.yaml_cfg:
                cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

            checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            if "ema" in checkpoint and checkpoint["ema"] is not None:
                state = checkpoint["ema"]["module"]
            else:
                state = checkpoint["model"]
            cfg.model.load_state_dict(state)
            wrapper = _DFINEDeployWrapper(cfg.model, cfg.postprocessor).to(self._device)
            wrapper.eval()

            # Warm-up
            with torch.inference_mode():
                x = torch.zeros((1, 3, 640, 640), device=self._device)
                sz = torch.tensor([[300, 300]], device=self._device)
                _ = wrapper(x, sz)
            return wrapper
        finally:
            os.chdir(str(prev_cwd))

    def get_model(self, model_id: str) -> Any:
        with self._lock:
            if model_id in self._models:
                return self._models[model_id]
            try:
                if model_id in ("YOLO26n", "YOLOv8s", "YOLOv8n"):
                    model = self._load_yolo(model_id)
                elif model_id == "D-FINE-n":
                    model = self._load_dfine()
                else:
                    raise ValueError(f"Unknown model_id: {model_id}")
                self._models[model_id] = model
                self._errors.pop(model_id, None)
                return model
            except Exception as exc:
                self._errors[model_id] = str(exc)
                raise

    def predict_one(
        self,
        model_id: str,
        image: Image.Image,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
    ) -> dict[str, Any]:
        rgb = image.convert("RGB")
        w, h = rgb.size
        model = self.get_model(model_id)

        detections: list[dict[str, Any]] = []

        with self._infer_lock:
            if self._device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            if model_id in ("YOLO26n", "YOLOv8s", "YOLOv8n"):
                results = model.predict(
                    source=rgb,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    device=0 if self._device == "cuda" else "cpu",
                    verbose=False,
                )
                if results and results[0].boxes is not None:
                    for box in results[0].boxes:
                        cid = int(box.cls.item())
                        score = float(box.conf.item())
                        x1, y1, x2, y2 = [round(float(v), 2) for v in box.xyxy[0].tolist()]
                        detections.append({
                            "class_id": cid,
                            "class_name": CLASS_ID_TO_NAME.get(cid, f"class_{cid}"),
                            "confidence": round(score, 4),
                            "bbox": [x1, y1, x2, y2],
                        })
            elif model_id == "D-FINE-n":
                transform = (
                    self._dfine_transform
                    if imgsz == 640
                    else T.Compose([T.Resize((imgsz, imgsz)), T.ToTensor()])
                )
                im_data = transform(rgb).unsqueeze(0).to(self._device)
                orig_size = torch.tensor([[w, h]], device=self._device)
                with torch.inference_mode():
                    labels, boxes, scores = model(im_data, orig_size)
                scr = scores[0]
                keep = scr >= conf
                for lab, b, s in zip(
                    labels[0][keep].tolist(),
                    boxes[0][keep].tolist(),
                    scr[keep].tolist(),
                ):
                    cid = int(lab)
                    x1, y1, x2, y2 = [round(float(v), 2) for v in b]
                    x1 = max(0.0, min(float(w), x1))
                    y1 = max(0.0, min(float(h), y1))
                    x2 = max(0.0, min(float(w), x2))
                    y2 = max(0.0, min(float(h), y2))
                    if x2 > x1 and y2 > y1:
                        detections.append({
                            "class_id": cid,
                            "class_name": CLASS_ID_TO_NAME.get(cid, f"class_{cid}"),
                            "confidence": round(float(s), 4),
                            "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        })
                detections.sort(key=lambda d: d["confidence"], reverse=True)

            if self._device == "cuda":
                torch.cuda.synchronize()
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fps = round(1000.0 / latency_ms, 1) if latency_ms > 0 else 0.0

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return {
            "model_id": model_id,
            "mode": "live",
            "device": self._device,
            "latency_ms": latency_ms,
            "fps": fps,
            "detections": detections,
            "summary": _summarize_detections(detections, w, h),
            "error": None,
        }

    def predict_mock(
        self,
        model_id: str,
        image: Image.Image,
        conf: float = 0.25,
        source_name: str = "demo.jpg",
        ground_truth: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Deterministic demo simulation when user toggles Demo Mode or weights unavailable."""
        rgb = image.convert("RGB")
        w, h = rgb.size
        seed_val = int(hashlib.md5(f"{source_name}:{model_id}".encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(seed_val)

        latency_ranges = {
            "YOLO26n": (7.5, 11.5),
            "YOLOv8n": (6.2, 9.8),
            "YOLOv8s": (7.5, 11.0),
            "D-FINE-n": (16.5, 24.0),
        }
        lo, hi = latency_ranges.get(model_id, (10.0, 20.0))
        latency_ms = round(rng.uniform(lo, hi), 2)

        detections: list[dict[str, Any]] = []
        if ground_truth:
            for gt in ground_truth:
                jitter = rng.uniform(-8, 8)
                x1, y1, x2, y2 = gt["bbox"]
                bx1 = max(0.0, round(x1 + jitter, 2))
                by1 = max(0.0, round(y1 + rng.uniform(-6, 6), 2))
                bx2 = min(float(w), round(x2 + rng.uniform(-6, 6), 2))
                by2 = min(float(h), round(y2 + rng.uniform(-6, 6), 2))
                base_conf = {"YOLO26n": 0.84, "YOLOv8n": 0.82, "YOLOv8s": 0.83, "D-FINE-n": 0.78}.get(model_id, 0.75)
                score = round(min(0.98, max(0.2, base_conf + rng.uniform(-0.14, 0.12))), 4)
                if score >= conf and bx2 > bx1 and by2 > by1:
                    detections.append({
                        "class_id": int(gt["class_id"]),
                        "class_name": str(gt["class_name"]),
                        "confidence": score,
                        "bbox": [bx1, by1, bx2, by2],
                    })
        else:
            count = rng.randint(1, 3)
            for _ in range(count):
                cls = rng.choice(PCB_CLASSES)
                bw = rng.uniform(w * 0.12, w * 0.28)
                bh = rng.uniform(h * 0.12, h * 0.28)
                x1 = rng.uniform(w * 0.1, w * 0.75)
                y1 = rng.uniform(h * 0.1, h * 0.75)
                score = round(rng.uniform(max(conf, 0.45), 0.94), 4)
                detections.append({
                    "class_id": cls["id"],
                    "class_name": cls["name"],
                    "confidence": score,
                    "bbox": [round(x1, 2), round(y1, 2), round(min(w, x1 + bw), 2), round(min(h, y1 + bh), 2)],
                })

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return {
            "model_id": model_id,
            "mode": "demo",
            "device": "simulated",
            "latency_ms": latency_ms,
            "fps": round(1000.0 / latency_ms, 1),
            "detections": detections,
            "summary": _summarize_detections(detections, w, h),
            "error": None,
        }


def compute_gt_match(
    detections: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    iou_thresh: float = 0.5,
) -> dict[str, Any]:
    if not ground_truth:
        return {"tp": 0, "fp": len(detections), "fn": 0, "precision": None, "recall": None, "f1": None, "avg_iou": None}

    matched_gt: set[int] = set()
    tp = 0
    matched_ious: list[float] = []
    for det in sorted(detections, key=lambda d: d["confidence"], reverse=True):
        best_iou = 0.0
        best_idx = -1
        for idx, gt in enumerate(ground_truth):
            if idx in matched_gt:
                continue
            if int(gt["class_id"]) != int(det["class_id"]):
                continue
            v = compute_iou(det["bbox"], gt["bbox"])
            if v > best_iou:
                best_iou = v
                best_idx = idx
        if best_idx >= 0 and best_iou >= iou_thresh:
            matched_gt.add(best_idx)
            tp += 1
            matched_ious.append(best_iou)

    fp = len(detections) - tp
    fn = len(ground_truth) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    avg_iou = sum(matched_ious) / len(matched_ious) if matched_ious else None

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "avg_iou": round(avg_iou, 4) if avg_iou is not None else None,
    }


def compute_pairwise_agreement(
    model_results: dict[str, dict[str, Any]],
    iou_thresh: float = 0.5,
) -> dict[str, Any]:
    ids = [m for m in MODEL_ORDER if m in model_results and not model_results[m].get("error")]
    matrix: dict[str, dict[str, float]] = {m: {} for m in ids}
    pair_scores: list[float] = []

    for i, a in enumerate(ids):
        dets_a = model_results[a]["detections"]
        for j, b in enumerate(ids):
            if i == j:
                matrix[a][b] = 1.0
                continue
            dets_b = model_results[b]["detections"]
            if not dets_a and not dets_b:
                score = 1.0
            elif not dets_a or not dets_b:
                score = 0.0
            else:
                used_b: set[int] = set()
                matched = 0
                for da in dets_a:
                    best_idx = -1
                    best_v = 0.0
                    for idx_b, db in enumerate(dets_b):
                        if idx_b in used_b or da["class_id"] != db["class_id"]:
                            continue
                        v = compute_iou(da["bbox"], db["bbox"])
                        if v > best_v:
                            best_v = v
                            best_idx = idx_b
                    if best_idx >= 0 and best_v >= iou_thresh:
                        used_b.add(best_idx)
                        matched += 1
                union = len(dets_a) + len(dets_b) - matched
                score = matched / union if union > 0 else 0.0
            matrix[a][b] = round(score, 4)
            if j > i:
                pair_scores.append(score)

    # Consensus boxes (matched by >= 2 models)
    all_boxes: list[dict[str, Any]] = []
    for m in ids:
        for d in model_results[m]["detections"]:
            all_boxes.append({"model": m, **d})

    clusters: list[list[dict[str, Any]]] = []
    for item in sorted(all_boxes, key=lambda x: x["confidence"], reverse=True):
        placed = False
        for cl in clusters:
            if any(c["model"] == item["model"] for c in cl):
                continue
            if cl[0]["class_id"] == item["class_id"] and compute_iou(cl[0]["bbox"], item["bbox"]) >= iou_thresh:
                cl.append(item)
                placed = True
                break
        if not placed:
            clusters.append([item])

    consensus_boxes = []
    for cl in clusters:
        models_hit = sorted({c["model"] for c in cl})
        n = len(cl)
        avg_box = [round(sum(c["bbox"][k] for c in cl) / n, 2) for k in range(4)]
        consensus_boxes.append({
            "class_id": cl[0]["class_id"],
            "class_name": cl[0]["class_name"],
            "avg_confidence": round(sum(c["confidence"] for c in cl) / n, 4),
            "bbox": avg_box,
            "vote_count": len(models_hit),
            "total_models": len(ids),
            "models": models_hit,
        })
    consensus_boxes.sort(key=lambda x: (-x["vote_count"], -x["avg_confidence"]))

    return {
        "matrix": matrix,
        "avg_pairwise_agreement": round(sum(pair_scores) / len(pair_scores), 4) if pair_scores else 0.0,
        "consensus_boxes": consensus_boxes,
        "full_agreement_count": sum(1 for c in consensus_boxes if c["vote_count"] == len(ids) and len(ids) > 1),
        "majority_agreement_count": sum(1 for c in consensus_boxes if c["vote_count"] >= 2),
        "total_unique_boxes": len(consensus_boxes),
    }


def build_comparison_summary(
    model_results: dict[str, dict[str, Any]],
    ground_truth: list[dict[str, Any]] | None = None,
    iou_thresh: float = 0.5,
) -> dict[str, Any]:
    agreement = compute_pairwise_agreement(model_results, iou_thresh=iou_thresh)
    valid = [m for m in MODEL_ORDER if m in model_results and not model_results[m].get("error")]

    fastest_model = min(valid, key=lambda m: model_results[m]["latency_ms"]) if valid else None
    most_confident_model = (
        max(valid, key=lambda m: model_results[m]["summary"]["avg_confidence"])
        if valid
        else None
    )
    most_detections_model = (
        max(valid, key=lambda m: model_results[m]["summary"]["total_detections"])
        if valid
        else None
    )

    gt_eval: dict[str, Any] = {}
    best_f1_model = None
    if ground_truth is not None:
        for m in valid:
            gt_eval[m] = compute_gt_match(model_results[m]["detections"], ground_truth, iou_thresh=iou_thresh)
        if gt_eval:
            best_f1_model = max(
                gt_eval.keys(),
                key=lambda m: (gt_eval[m]["f1"] if gt_eval[m]["f1"] is not None else -1, -(model_results[m]["latency_ms"])),
            )

    return {
        "fastest_model": fastest_model,
        "most_confident_model": most_confident_model,
        "most_detections_model": most_detections_model,
        "best_f1_model": best_f1_model,
        "avg_pairwise_agreement": agreement["avg_pairwise_agreement"],
        "agreement": agreement,
        "gt_eval": gt_eval if ground_truth is not None else None,
    }


detector_manager = ModelManager()
