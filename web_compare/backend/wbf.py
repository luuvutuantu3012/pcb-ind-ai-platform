"""Standard Weighted Boxes Fusion (Solovyev et al., 2021) with per-source deduplication.

Shared by both Web Compare (port 8000) and PCB AOI Inspector (port 8001).
Per-source deduplication prevents DETR/D-FINE overlapping queries from inflating scores.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def weighted_boxes_fusion(
    boxes_list: list[list[list[float]]],
    scores_list: list[list[float]],
    labels_list: list[list[int]],
    weights: list[float],
    source_names: list[str] | None = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.01,
    max_det: int = 100,
) -> list[dict[str, Any]]:
    """Run WBF and return fused detections sorted by score descending.

    Each returned item contains:
        - class_id: int
        - confidence: float
        - bbox: [x1, y1, x2, y2]
        - votes: int (number of distinct model names contributing)
        - voted_by: list[str]
    """
    weight_sum = float(sum(weights))
    if weight_sum <= 0:
        return []
    names = source_names or [f"src_{i}" for i in range(len(weights))]

    by_class: dict[int, list[tuple[np.ndarray, float, float, int, str]]] = {}
    for src_idx, (bxs, scrs, labs) in enumerate(zip(boxes_list, scores_list, labels_list)):
        w = float(weights[src_idx])
        sname = names[src_idx]
        for b, s, c in zip(bxs, scrs, labs):
            if float(s) < skip_box_thr:
                continue
            by_class.setdefault(int(c), []).append(
                (np.asarray(b, dtype=np.float64), float(s) * w, w, src_idx, sname)
            )

    fused: list[dict[str, Any]] = []
    for cls_id, items in by_class.items():
        items.sort(key=lambda x: x[1], reverse=True)
        clusters: list[list[tuple[np.ndarray, float, float, int, str]]] = []
        cluster_src_ids: list[set[int]] = []
        weighted_boxes: list[np.ndarray] = []

        for box, ws, w, src_idx, sname in items:
            best_i = -1
            best_iou = iou_thr
            for idx, wb in enumerate(weighted_boxes):
                if src_idx in cluster_src_ids[idx]:
                    continue
                v = iou_xyxy(box, wb)
                if v > best_iou:
                    best_iou = v
                    best_i = idx
            if best_i >= 0:
                clusters[best_i].append((box, ws, w, src_idx, sname))
                cluster_src_ids[best_i].add(src_idx)
                cl = clusters[best_i]
                tot_s = sum(x[1] for x in cl)
                weighted_boxes[best_i] = sum(x[0] * x[1] for x in cl) / max(tot_s, 1e-9)
            else:
                clusters.append([(box, ws, w, src_idx, sname)])
                cluster_src_ids.append({src_idx})
                weighted_boxes.append(box.copy())

        for cl, wb in zip(clusters, weighted_boxes):
            score = min(1.0, sum(x[1] for x in cl) / weight_sum)
            voted_models = sorted({x[4] for x in cl})
            fused.append({
                "class_id": cls_id,
                "confidence": round(float(score), 5),
                "bbox": [round(float(v), 2) for v in wb.tolist()],
                "votes": len(voted_models),
                "voted_by": voted_models,
            })

    fused.sort(key=lambda d: d["confidence"], reverse=True)
    return fused[:max_det]
