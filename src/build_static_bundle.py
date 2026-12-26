"""
Build complete static_data bundles for BOTH web_compare & web_pcb_app so they
can run 100% permanently 24/7 on free Hugging Face Static Spaces with:
  1. All real Opt V2 training curves, unified benchmark, plots & 8-defect KB
  2. Real RTX 5060 4-model raw detections (conf>=0.05) on all 52 demo samples
  3. Real ONNX models (YOLOv8n Opt V2 & YOLO26n Opt V2) for live in-browser
     AI inference on ANY custom uploaded or mobile-camera PCB photo!
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import onnx
from PIL import Image
from ultralytics import YOLO

from web_compare.backend.config import MODEL_ORDER, MODEL_SPECS, PCB_CLASSES
from web_compare.backend.detectors import detector_manager
from web_compare.backend.metrics import list_plot_artifacts, load_all_training, load_unified_benchmark
from web_pcb_app.backend.knowledge import DEFECT_BY_ID, DEFECT_KB

COMPARE_PUBLIC = ROOT / "web_compare" / "frontend" / "public" / "static_data"
AOI_PUBLIC = ROOT / "web_pcb_app" / "frontend" / "public" / "static_data"

COMPARE_URL = "https://tuantu3012-pcb-ai-compare.static.hf.space/"
AOI_URL = "https://tuantu3012-pcb-aoi-inspector.static.hf.space/"


def export_onnx_models(out_dir: Path) -> dict[str, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {}
    for mid, fname in [
        ("YOLOv8n", "yolov8n_opt_v2.onnx"),
        ("YOLO26n", "yolo26n_opt_v2.onnx"),
    ]:
        weights = Path(MODEL_SPECS[mid]["weights_path"])
        target = out_dir / fname
        if not target.is_file():
            print(f"[ONNX] Exporting {mid} from {weights}...")
            m = YOLO(str(weights))
            exported = Path(m.export(format="onnx", imgsz=640, opset=12, simplify=True, dynamic=False))
            shutil.move(str(exported), str(target))
        om = onnx.load(str(target))
        out_shapes = []
        for o in om.graph.output:
            dims = [d.dim_value for d in o.type.tensor_type.shape.dim]
            out_shapes.append({"name": o.name, "shape": dims})
        inp_name = om.graph.input[0].name
        sz_mb = round(target.stat().st_size / (1024 * 1024), 2)
        meta[mid] = {"file": fname, "size_mb": sz_mb, "input": inp_name, "outputs": out_shapes}
        print(f"[ONNX] Ready {mid}: {fname} ({sz_mb} MB) | input={inp_name} | outputs={out_shapes}")
    return meta


def load_demo_samples() -> dict[str, list[dict]]:
    samples_by_split: dict[str, list[dict]] = {"test": [], "val": []}
    for split in ("test", "val"):
        ann_path = ROOT / "demo_samples" / "annotations" / f"{split}.json"
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        anns_by_img: dict[int, list[dict]] = {}
        for a in data.get("annotations", []):
            img_id = int(a["image_id"])
            x, y, w, h = [float(v) for v in a["bbox"]]
            cid = int(a["category_id"])
            cname = DEFECT_BY_ID[cid]["name"] if cid in DEFECT_BY_ID else f"class_{cid}"
            anns_by_img.setdefault(img_id, []).append({
                "class_id": cid,
                "class_name": cname,
                "bbox": [round(x, 2), round(y, 2), round(x + w, 2), round(y + h, 2)],
            })
        for im in data.get("images", []):
            img_id = int(im["id"])
            fname = Path(im["file_name"]).name
            fp = ROOT / "demo_samples" / "images" / split / fname
            if not fp.is_file():
                continue
            gt = anns_by_img.get(img_id, [])
            samples_by_split[split].append({
                "image_id": img_id,
                "name": fname,
                "file_name": f"images/{split}/{fname}",
                "split": split,
                "width": int(im["width"]),
                "height": int(im["height"]),
                "gt_count": len(gt),
                "classes": sorted({g["class_name"] for g in gt}),
                "ground_truth": gt,
                "url": f"./static_data/samples/images/{split}/{fname}",
            })
        samples_by_split[split].sort(key=lambda x: (-x["gt_count"], x["name"]))
    return samples_by_split


def precompute_4model_preds(samples_by_split: dict[str, list[dict]]) -> dict[str, dict]:
    print("[GPU] Precomputing real 4-model RTX 5060 raw detections (conf>=0.05) on all 52 demo samples...")
    preds: dict[str, dict] = {}
    all_items = samples_by_split["test"] + samples_by_split["val"]
    for idx, s in enumerate(all_items):
        key = f"{s['split']}/{s['name']}"
        fp = ROOT / "demo_samples" / "images" / s["split"] / s["name"]
        with Image.open(fp) as im:
            rgb = im.convert("RGB")
        entry = {}
        for mid in MODEL_ORDER:
            r = detector_manager.predict_one(mid, rgb, conf=0.05, iou=0.60, imgsz=640)
            entry[mid] = {
                "latency_ms": r["latency_ms"],
                "fps": r["fps"],
                "detections": [
                    {
                        "class_id": int(d["class_id"]),
                        "class_name": d["class_name"],
                        "confidence": round(float(d["confidence"]), 4),
                        "bbox": [round(float(v), 2) for v in d["bbox"]],
                    }
                    for d in r["detections"][:40]
                ],
            }
        preds[key] = entry
        if (idx + 1) % 15 == 0 or idx == len(all_items) - 1:
            print(f"      -> {idx + 1}/{len(all_items)} samples done")
    return preds


def build_bundles():
    for d in (COMPARE_PUBLIC, AOI_PUBLIC):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # 1. Export ONNX models into COMPARE_PUBLIC/models and copy to AOI_PUBLIC/models
    onnx_meta = export_onnx_models(COMPARE_PUBLIC / "models")
    shutil.copytree(COMPARE_PUBLIC / "models", AOI_PUBLIC / "models", dirs_exist_ok=True)

    # 2. Copy demo sample images
    for dst in (COMPARE_PUBLIC / "samples" / "images", AOI_PUBLIC / "samples" / "images"):
        shutil.copytree(ROOT / "demo_samples" / "images", dst, dirs_exist_ok=True)

    # 3. Load samples & run real 4-model inference
    samples_by_split = load_demo_samples()
    preds = precompute_4model_preds(samples_by_split)

    # 4. Copy plot artifacts for web_compare & rewrite artifact URLs
    artifacts_raw = list_plot_artifacts()
    artifacts_static: dict[str, list[dict]] = {}
    art_root = COMPARE_PUBLIC / "artifacts"
    for mid, items in artifacts_raw.items():
        spec = MODEL_SPECS[mid]
        out_list = []
        for it in items:
            base_dir = spec.get("test_dir") if it["split"] == "test" else spec.get("run_dir")
            fname = Path(it["url"]).name
            src_f = Path(base_dir) / fname if base_dir else None
            if src_f and src_f.is_file():
                dst_f = art_root / mid / it["split"] / fname
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_f, dst_f)
                out_list.append({
                    **it,
                    "url": f"./static_data/artifacts/{mid}/{it['split']}/{fname}",
                })
        artifacts_static[mid] = out_list

    # 5. Build overview.json for web_compare
    specs = []
    for mid in MODEL_ORDER:
        s = MODEL_SPECS[mid]
        specs.append({
            "id": s["id"],
            "name": s["name"],
            "short_name": s["short_name"],
            "family": s["family"],
            "architecture": s["architecture"],
            "framework": s["framework"],
            "accent_color": s["accent_color"],
            "accent_bg": s["accent_bg"],
            "default_imgsz": s["default_imgsz"],
            "target_epochs": s["target_epochs"],
            "description": s["description"],
            "weights_exists": True,
        })

    overview_data = {
        "dataset": {
            "name": "PCB-IND v4",
            "num_classes": len(PCB_CLASSES),
            "classes": PCB_CLASSES,
            "resolution": "300 × 300 px (ROI patches, resized 640 × 640)",
            "splits": {"train": 3833, "val": 478, "test": 478},
        },
        "runtime": {
            "device": "wasm",
            "gpu_name": "Cloud 24/7 · ONNX Web AI + RTX 5060 Benchmark",
            "cuda_available": True,
            "torch_version": "ONNX Web Runtime + Opt V2",
            "models": {
                mid: {"loaded": True, "weights_exists": True, "error": None, "device": "cloud"}
                for mid in MODEL_ORDER
            },
        },
        "models": specs,
        "training": load_all_training(),
        "benchmark": load_unified_benchmark(),
        "artifacts": artifacts_static,
        "stats": {"saved_comparisons": 0, "legacy_inspections": 0},
        "pcb_app_url": AOI_URL,
        "onnx_models": onnx_meta,
    }
    (COMPARE_PUBLIC / "overview.json").write_text(json.dumps(overview_data, ensure_ascii=False), encoding="utf-8")
    (COMPARE_PUBLIC / "samples.json").write_text(json.dumps(samples_by_split, ensure_ascii=False), encoding="utf-8")
    (COMPARE_PUBLIC / "sample_preds.json").write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")

    # 6. Build meta.json, guide.json, samples.json, sample_preds.json for web_pcb_app
    meta_data = {
        "defects": DEFECT_KB,
        "engines": [
            {
                "id": "Ensemble",
                "name": "Ensemble WBF (4 mô hình)",
                "badge": "Khuyên dùng · 58.1% mAP50:95",
                "desc": "Weighted Boxes Fusion 4 mô hình (D-FINE-n + YOLOv8n + YOLOv8s + YOLO26n), 77.5% TEST / 87.9% VAL.",
            },
            {
                "id": "Ensemble-TTA",
                "name": "Ensemble WBF + TTA",
                "badge": "Chính xác tối đa · 78.3%",
                "desc": "WBF kết hợp tổng hợp đa góc nhìn giúp bắt tốt lỗi nhỏ open & vết ố stain.",
            },
            {
                "id": "D-FINE-n",
                "name": "D-FINE-n Opt V2",
                "badge": "Đơn tốt nhất · 74.9% mAP@50",
                "desc": "Transformer end-to-end tổng quát hóa cao nhất trên tập TEST (mAP@50:95 = 54.5%).",
            },
            {
                "id": "YOLOv8n",
                "name": "YOLOv8n Opt V2",
                "badge": "Siêu nhanh · 104 FPS · ONNX Live",
                "desc": "Best F1 mô hình đơn cao nhất (75.8%), chạy AI trực tiếp trên trình duyệt cho mọi ảnh tải lên.",
            },
            {
                "id": "YOLOv8s",
                "name": "YOLOv8s Opt V2",
                "badge": "Bản Small · 11.1M params",
                "desc": "Đạt 82.3% mAP@50 VAL, tăng khả năng tách vết bẩn stain (+3.3% TEST), ~115 FPS.",
            },
            {
                "id": "YOLO26n",
                "name": "YOLO26n Opt V2",
                "badge": "Siêu nhẹ · 2.5M · ONNX Live",
                "desc": "Kiến trúc NMS-free siêu nhẹ, chạy AI trực tiếp trên trình duyệt PC & Mobile.",
            },
        ],
        "runtime": {
            "device": "wasm",
            "gpu_name": "Cloud 24/7 · ONNX Web AI",
            "cuda_available": True,
            "torch_version": "ONNX Web Runtime",
        },
        "compare_app_url": COMPARE_URL,
        "onnx_models": onnx_meta,
    }
    pool = samples_by_split["test"] + samples_by_split["val"]
    guide_items = []
    for kb in DEFECT_KB:
        examples = [s for s in pool if kb["name"] in s["classes"]][:4]
        guide_items.append({
            **kb,
            "examples": [
                {
                    "name": s["name"],
                    "split": s["split"],
                    "url": s["url"],
                    "width": s["width"],
                    "height": s["height"],
                    "boxes": [g for g in s["ground_truth"] if g["class_name"] == kb["name"]],
                }
                for s in examples
            ],
        })

    (AOI_PUBLIC / "meta.json").write_text(json.dumps(meta_data, ensure_ascii=False), encoding="utf-8")
    (AOI_PUBLIC / "guide.json").write_text(json.dumps({"items": guide_items}, ensure_ascii=False), encoding="utf-8")
    (AOI_PUBLIC / "samples.json").write_text(json.dumps(samples_by_split, ensure_ascii=False), encoding="utf-8")
    (AOI_PUBLIC / "sample_preds.json").write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")

    # Summary sizes
    for label, folder in [("web_compare static_data", COMPARE_PUBLIC), ("web_pcb_app static_data", AOI_PUBLIC)]:
        total_mb = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / (1024 * 1024)
        print(f"[DONE] {label}: {total_mb:.2f} MB")


if __name__ == "__main__":
    build_bundles()
