"""Build optimized training dataset V2 targeting bottleneck classes (`open` & `stain`).

Design principles:
1. ZERO DATA LEAKAGE: `val` and `test` splits remain 100% identical to the original
   PCB-IND v4 benchmark (hardlinked images + original labels) so all before/after
   metrics are strictly comparable.
2. STAIN LABEL CLEANING: Applies the 8 manually audited `stain` train label
   corrections from `YOLO_STAIN_REVIEW/labels/train/`.
3. TARGETED BALANCED AUGMENTATION (train only, disk-efficient via NTFS hardlinks):
   - Class 7 (`open`, only 81 imgs / 101 boxes): 4 physically valid transforms
     (rot90, rot180, rot270, hflip + gentle CLAHE contrast) -> ~5x coverage.
   - Class 5 (`stain`, 435 imgs / 493 boxes): 1 contrast-enhanced LAB-CLAHE +
     vertical flip / rot90 variant -> ~2x coverage with clearer surface stain edges.
   - Class 6 (`short`, critical defect, 240 imgs): 1 rot180 variant for images
     containing `short` not already augmented -> improves critical defect recall.
4. DUAL FORMAT OUTPUT: Generates both `YOLO_OPT_V2/` (Ultralytics YOLO) and
   `COCO_DFINE_OPT_V2/` (D-FINE COCO JSON pointing to `YOLO_OPT_V2/images/...`).
"""

from __future__ import annotations

import collections
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC_YOLO = ROOT / "YOLO"
STAIN_REVIEW_TRAIN = ROOT / "YOLO_STAIN_REVIEW" / "labels" / "train"

DST_YOLO = ROOT / "YOLO_OPT_V2"
DST_COCO = ROOT / "COCO_DFINE_OPT_V2"
REPORT_PATH = ROOT / "results" / "comparison" / "dataset_opt_v2_report.json"

CLASS_NAMES = [
    "mouse_bite",       # 0
    "missing_copper",   # 1
    "scratch",          # 2
    "spurious_copper",  # 3
    "copper_burr",      # 4
    "stain",            # 5
    "short",            # 6
    "open",             # 7
]


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _read_yolo_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    if not path.is_file():
        return []
    boxes: list[tuple[int, float, float, float, float]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        p = raw.split()
        if len(p) != 5:
            continue
        cls = int(p[0])
        xc, yc, w, h = map(float, p[1:])
        xc = min(max(xc, 0.0), 1.0)
        yc = min(max(yc, 0.0), 1.0)
        w = min(max(w, 1e-4), 1.0)
        h = min(max(h, 1e-4), 1.0)
        boxes.append((cls, xc, yc, w, h))
    return boxes


def _write_yolo_labels(path: Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _imread_unicode(path: Path) -> np.ndarray | None:
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _imwrite_unicode(path: Path, bgr: np.ndarray, quality: int = 95) -> bool:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return False
    path.write_bytes(buf.tobytes())
    return True


def _apply_clahe_lab(bgr: np.ndarray, clip_limit: float = 2.0, grid: int = 8) -> np.ndarray:
    """Gentle local contrast boost on Luminance channel without distorting PCB copper hue."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid))
    l_eq = clahe.apply(l_ch)
    # Blend 60% enhanced + 40% original so it stays natural
    l_blend = cv2.addWeighted(l_eq, 0.6, l_ch, 0.4, 0)
    return cv2.cvtColor(cv2.merge([l_blend, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def _transform(
    bgr: np.ndarray,
    boxes: list[tuple[int, float, float, float, float]],
    mode: str,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Exact geometric + photometric image & YOLO-box transforms."""
    if mode == "rot90":
        # 90 deg CCW: cv2.ROTATE_90_COUNTERCLOCKWISE -> (x', y') = (y, 1 - x)
        out_img = cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        out_boxes = [(c, y, 1.0 - x, h, w) for c, x, y, w, h in boxes]
    elif mode == "rot180":
        out_img = cv2.rotate(bgr, cv2.ROTATE_180)
        out_boxes = [(c, 1.0 - x, 1.0 - y, w, h) for c, x, y, w, h in boxes]
    elif mode == "rot270":
        # 90 deg CW: cv2.ROTATE_90_CLOCKWISE -> (x', y') = (1 - y, x)
        out_img = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
        out_boxes = [(c, 1.0 - y, x, h, w) for c, x, y, w, h in boxes]
    elif mode == "hflip_clahe":
        out_img = _apply_clahe_lab(cv2.flip(bgr, 1), clip_limit=2.0)
        out_boxes = [(c, 1.0 - x, y, w, h) for c, x, y, w, h in boxes]
    elif mode == "vflip_clahe":
        out_img = _apply_clahe_lab(cv2.flip(bgr, 0), clip_limit=2.2)
        out_boxes = [(c, x, 1.0 - y, w, h) for c, x, y, w, h in boxes]
    else:
        raise ValueError(f"Unknown transform mode: {mode}")

    # Validate & clamp
    valid_boxes: list[tuple[int, float, float, float, float]] = []
    for c, x, y, w, h in out_boxes:
        x1 = max(0.0, x - w / 2.0)
        y1 = max(0.0, y - h / 2.0)
        x2 = min(1.0, x + w / 2.0)
        y2 = min(1.0, y + h / 2.0)
        nw = x2 - x1
        nh = y2 - y1
        if nw > 1e-4 and nh > 1e-4:
            valid_boxes.append((c, (x1 + x2) / 2.0, (y1 + y2) / 2.0, nw, nh))
    return out_img, valid_boxes


def _self_test_transforms() -> None:
    """Verify geometric box math matches actual pixel coordinates on a synthetic marker."""
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    # Bright rectangle at x=[30..90], y=[60..100] -> xc=60/300=0.2, yc=80/300=0.2667, w=0.2, h=0.1333
    img[60:100, 30:90] = 255
    box = [(7, 60 / 300, 80 / 300, 60 / 300, 40 / 300)]
    for m in ("rot90", "rot180", "rot270", "hflip_clahe", "vflip_clahe"):
        t_img, t_boxes = _transform(img, box, m)
        ys, xs = np.where(t_img[:, :, 0] > 128)
        gt_x1, gt_x2 = xs.min(), xs.max() + 1
        gt_y1, gt_y2 = ys.min(), ys.max() + 1
        _, xc, yc, w, h = t_boxes[0]
        px1, py1 = (xc - w / 2) * 300, (yc - h / 2) * 300
        px2, py2 = (xc + w / 2) * 300, (yc + h / 2) * 300
        assert abs(px1 - gt_x1) <= 1.5 and abs(px2 - gt_x2) <= 1.5, f"{m} x mismatch"
        assert abs(py1 - gt_y1) <= 1.5 and abs(py2 - gt_y2) <= 1.5, f"{m} y mismatch"


def _count_split(label_dir: Path) -> dict[str, Any]:
    box_cnt: collections.Counter[int] = collections.Counter()
    img_cls: dict[int, int] = collections.Counter()
    files = list(label_dir.glob("*.txt"))
    empty = 0
    for f in files:
        boxes = _read_yolo_labels(f)
        if not boxes:
            empty += 1
            continue
        seen = set()
        for c, *_ in boxes:
            box_cnt[c] += 1
            seen.add(c)
        for c in seen:
            img_cls[c] += 1
    return {
        "num_images": len(files),
        "num_empty": empty,
        "num_boxes": sum(box_cnt.values()),
        "per_class": {
            CLASS_NAMES[i]: {"boxes": box_cnt[i], "images": img_cls[i]}
            for i in range(len(CLASS_NAMES))
        },
    }


def _export_coco_split(split: str, img_dir: Path, lbl_dir: Path, out_json: Path) -> None:
    images_list = []
    anns_list = []
    ann_id = 1
    img_files = sorted(img_dir.glob("*.jpg"))
    for img_id, img_path in enumerate(img_files):
        # All PCB-IND patches are 300x300, verify quickly via header if needed
        w_img, h_img = 300, 300
        images_list.append({
            "id": img_id,
            "file_name": f"images/{split}/{img_path.name}",
            "width": w_img,
            "height": h_img,
        })
        boxes = _read_yolo_labels(lbl_dir / f"{img_path.stem}.txt")
        for c, xc, yc, bw, bh in boxes:
            x = max(0.0, (xc - bw / 2.0) * w_img)
            y = max(0.0, (yc - bh / 2.0) * h_img)
            ww = min(w_img - x, bw * w_img)
            hh = min(h_img - y, bh * h_img)
            if ww <= 0.5 or hh <= 0.5:
                continue
            anns_list.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": c,
                "bbox": [round(x, 2), round(y, 2), round(ww, 2), round(hh, 2)],
                "area": round(ww * hh, 2),
                "iscrowd": 0,
            })
            ann_id += 1

    coco_obj = {
        "info": {
            "description": f"PCB-IND v4 Optimized V2 ({split})",
            "date_created": datetime.now().astimezone().isoformat(timespec="seconds"),
        },
        "categories": [{"id": i, "name": n} for i, n in enumerate(CLASS_NAMES)],
        "images": images_list,
        "annotations": anns_list,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(coco_obj, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    print("=" * 66)
    print(" PCB-IND v4 — XÂY DỰNG BỘ DỮ LIỆU TỐI ƯU V2 (OPEN & STAIN)")
    print("=" * 66)

    _self_test_transforms()
    print("[OK] Geometric transform unit-test passed (pixel-exact bbox math).")

    if DST_YOLO.exists():
        print(f"Xóa thư mục cũ {DST_YOLO.name}...")
        shutil.rmtree(DST_YOLO)
    if DST_COCO.exists():
        shutil.rmtree(DST_COCO)

    before_stats = _count_split(SRC_YOLO / "labels" / "train")

    # 1. Hardlink VAL & TEST untouched (strictly fair benchmark)
    for split in ("val", "test"):
        src_imgs = sorted((SRC_YOLO / "images" / split).glob("*.jpg"))
        for p in src_imgs:
            _link_or_copy(p, DST_YOLO / "images" / split / p.name)
            lbl = SRC_YOLO / "labels" / split / f"{p.stem}.txt"
            if lbl.is_file():
                _link_or_copy(lbl, DST_YOLO / "labels" / split / lbl.name)
        print(f"[OK] Hardlinked {split.upper()} untouched: {len(src_imgs)} images.")

    # 2. Copy/Hardlink TRAIN + apply 8 audited stain train labels
    train_img_dst = DST_YOLO / "images" / "train"
    train_lbl_dst = DST_YOLO / "labels" / "train"
    train_img_dst.mkdir(parents=True, exist_ok=True)
    train_lbl_dst.mkdir(parents=True, exist_ok=True)

    reviewed_map = {}
    if STAIN_REVIEW_TRAIN.is_dir():
        for rf in STAIN_REVIEW_TRAIN.glob("*.txt"):
            reviewed_map[rf.name] = rf

    src_train_imgs = sorted((SRC_YOLO / "images" / "train").glob("*.jpg"))
    stain_overrides_applied = 0
    aug_counts = {"open": 0, "stain": 0, "short": 0}

    for img_path in src_train_imgs:
        stem = img_path.stem
        lbl_name = f"{stem}.txt"
        _link_or_copy(img_path, train_img_dst / img_path.name)

        if lbl_name in reviewed_map:
            shutil.copy2(reviewed_map[lbl_name], train_lbl_dst / lbl_name)
            stain_overrides_applied += 1
        else:
            src_lbl = SRC_YOLO / "labels" / "train" / lbl_name
            if src_lbl.is_file():
                shutil.copy2(src_lbl, train_lbl_dst / lbl_name)

        boxes = _read_yolo_labels(train_lbl_dst / lbl_name)
        classes_in = {c for c, *_ in boxes}

        # Targeted offline augmentation (train only!)
        modes_to_make: list[tuple[str, str]] = []
        if 7 in classes_in:  # open (extreme minority: 81 images)
            modes_to_make.extend([
                ("rot90", "open"),
                ("rot180", "open"),
                ("rot270", "open"),
                ("hflip_clahe", "open"),
            ])
        elif 5 in classes_in:  # stain (hardest blurry surface defect)
            modes_to_make.append(("vflip_clahe", "stain"))
        elif 6 in classes_in:  # short (critical defect, moderate minority)
            modes_to_make.append(("rot180", "short"))

        if modes_to_make:
            bgr = _imread_unicode(img_path)
            if bgr is None:
                continue
            for mode, tag in modes_to_make:
                aug_img, aug_boxes = _transform(bgr, boxes, mode)
                aug_stem = f"{stem}__aug_{tag}_{mode}"
                if _imwrite_unicode(train_img_dst / f"{aug_stem}.jpg", aug_img, quality=95):
                    _write_yolo_labels(train_lbl_dst / f"{aug_stem}.txt", aug_boxes)
                    aug_counts[tag] += 1

    print(f"[OK] Applied {stain_overrides_applied} reviewed `stain` train labels.")
    print(f"[OK] Generated augmented train images: {aug_counts} (total +{sum(aug_counts.values())})")

    # 3. Write YOLO data.yaml
    data_yaml = {
        "path": str(DST_YOLO).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: n for i, n in enumerate(CLASS_NAMES)},
    }
    (DST_YOLO / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    # 4. Export synced COCO JSONs for D-FINE-n
    for split in ("train", "val", "test"):
        _export_coco_split(
            split,
            DST_YOLO / "images" / split,
            DST_YOLO / "labels" / split,
            DST_COCO / "annotations" / f"{split}.json",
        )
    print(f"[OK] Exported COCO_DFINE_OPT_V2 annotations (train/val/test).")

    after_stats = _count_split(train_lbl_dst)

    # Summary table
    print("\nPHÂN BỐ TẬP TRAIN TRƯỚC -> SAU TỐI ƯU V2:")
    print(f"  Tổng ảnh : {before_stats['num_images']} -> {after_stats['num_images']}")
    print(f"  Tổng box : {before_stats['num_boxes']} -> {after_stats['num_boxes']}")
    print(f"  {'Lớp lỗi':<17} | {'Box cũ':>7} -> {'Box mới':>7} | {'Ảnh cũ':>7} -> {'Ảnh mới':>7}")
    print("  " + "-" * 58)
    for cname in CLASS_NAMES:
        b = before_stats["per_class"][cname]
        a = after_stats["per_class"][cname]
        print(
            f"  {cname:<17} | {b['boxes']:>7} -> {a['boxes']:>7} | {b['images']:>7} -> {a['images']:>7}"
        )

    # Save JSON report
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "stain_train_overrides": stain_overrides_applied,
        "augmented_images": aug_counts,
        "before_train": before_stats,
        "after_train": after_stats,
        "yolo_data_yaml": str(DST_YOLO / "data.yaml"),
        "coco_train_json": str(DST_COCO / "annotations" / "train.json"),
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
