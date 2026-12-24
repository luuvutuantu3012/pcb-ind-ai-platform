from __future__ import annotations

import io
import json
import os
import random
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont, ImageOps

# Reuse verified model manager & standard WBF from web_compare without modifying it
from web_compare.backend.detectors import detector_manager
from web_compare.backend.wbf import weighted_boxes_fusion

from .db import (
    ROOT,
    delete_inspection,
    get_analytics,
    get_inspection,
    init_db,
    list_inspections,
    save_inspection,
)
from .knowledge import DEFECT_BY_ID, DEFECT_BY_NAME, DEFECT_KB, evaluate_verdict
from .pdf_export import create_single_pdf, export_csv

APP_DIR = Path(__file__).resolve().parents[1]

app = FastAPI(
    title="PCB AOI Defect Classifier App",
    version="1.0.0",
    description="Ứng dụng kiểm tra và phân biệt 8 loại lỗi bo mạch PCB (YOLO26n, YOLOv8n, D-FINE-n, Ensemble WBF).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()

# Cache sample images by split and by defect class
_samples_cache: dict[str, list[dict[str, Any]]] = {}


def _resolve_sample_sources(split: str) -> tuple[Path, Path]:
    full_ann = ROOT / "COCO_DFINE" / "annotations" / f"{split}.json"
    full_img_root = ROOT / "COCO"
    if full_ann.is_file() and (full_img_root / "images" / split).is_dir():
        return full_ann, full_img_root
    return ROOT / "demo_samples" / "annotations" / f"{split}.json", ROOT / "demo_samples"


def _resolve_sample_image(split: str, filename: str) -> Path | None:
    safe_name = Path(filename).name
    for base in (ROOT / "COCO", ROOT / "demo_samples"):
        cand = base / "images" / split / safe_name
        if cand.is_file():
            return cand
    return None


def _load_samples(split: str) -> list[dict[str, Any]]:
    if split not in ("test", "val"):
        raise HTTPException(status_code=400, detail="split phải là test hoặc val.")
    if split in _samples_cache:
        return _samples_cache[split]
    ann_path, img_root = _resolve_sample_sources(split)
    if not ann_path.is_file():
        return []
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    anns_by_img: dict[int, list[dict[str, Any]]] = {}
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
    items = []
    for im in data.get("images", []):
        fname = Path(im["file_name"]).name
        fp = img_root / "images" / split / fname
        if not fp.is_file():
            continue
        gt = anns_by_img.get(int(im["id"]), [])
        items.append({
            "name": fname,
            "split": split,
            "width": int(im["width"]),
            "height": int(im["height"]),
            "gt_count": len(gt),
            "classes": sorted({g["class_name"] for g in gt}),
            "ground_truth": gt,
            "url": f"/api/samples/{split}/image/{fname}",
        })
    _samples_cache[split] = items
    return items


def _draw_annotated(image: Image.Image, detections: list[dict[str, Any]]) -> Image.Image:
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    font = None
    for fpath in (
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        try:
            if Path(fpath).is_file():
                font = ImageFont.truetype(fpath, 11)
                break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    for det in detections:
        kb = DEFECT_BY_NAME.get(det["class_name"], {})
        color = kb.get("color", "#0d9488")
        x1, y1, x2, y2 = det["bbox"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"{det['class_name']} {det['confidence']*100:.0f}%"
        bbox_t = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox_t[2] - bbox_t[0], bbox_t[3] - bbox_t[1]
        ly = max(0, y1 - th - 5) if y1 > th + 5 else y2 + 2
        draw.rectangle([x1, ly, x1 + tw + 6, ly + th + 4], fill=color)
        draw.text((x1 + 3, ly + 1), label, fill="white", font=font)
    return out


def _enrich_detections(detections: list[dict[str, Any]], width: int, height: int) -> list[dict[str, Any]]:
    img_area = max(1.0, float(width * height))
    enriched = []
    for d in detections:
        kb = DEFECT_BY_NAME.get(d["class_name"], {})
        x1, y1, x2, y2 = d["bbox"]
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        area_pct = round((bw * bh) / img_area * 100.0, 2)
        enriched.append({
            **d,
            "label_vi": kb.get("label_vi", d["class_name"]),
            "severity": kb.get("severity", "minor"),
            "severity_vi": kb.get("severity_vi", "Nhẹ"),
            "color": kb.get("color", "#0d9488"),
            "width_px": round(bw, 1),
            "height_px": round(bh, 1),
            "area_pct": area_pct,
        })
    return enriched


def _invert_bbox(bbox: list[float], view: str, w: int, h: int) -> list[float]:
    x1, y1, x2, y2 = bbox
    if view == "hflip":
        return [round(w - x2, 2), round(y1, 2), round(w - x1, 2), round(y2, 2)]
    if view == "vflip":
        return [round(x1, 2), round(h - y2, 2), round(x2, 2), round(h - y1, 2)]
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def _run_ensemble(
    image: Image.Image,
    conf: float,
    iou: float,
    imgsz: int,
    mode: str,
    source_name: str,
    use_tta: bool = False,
    ground_truth: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    """Run 3-model Weighted Boxes Fusion (Solovyev et al., 2021), optionally with Flip TTA."""
    w, h = image.size
    model_weights = [("D-FINE-n", 1.40), ("YOLOv8n", 1.25), ("YOLOv8s", 0.90), ("YOLO26n", 0.85)]

    boxes_list: list[list[list[float]]] = []
    scores_list: list[list[float]] = []
    labels_list: list[list[int]] = []
    weights_list: list[float] = []
    source_names: list[str] = []

    total_ms = 0.0
    per_model_counts: dict[str, int] = {}
    pre_conf = max(0.05, min(0.15, conf * 0.5))

    for mid, base_w in model_weights:
        views = (
            (["orig", "hflip"] if mid == "D-FINE-n" else ["orig", "hflip", "vflip"])
            if (use_tta and mode != "demo")
            else ["orig"]
        )
        per_view_w = base_w / len(views)
        for view in views:
            if view == "orig":
                v_img = image
            elif view == "hflip":
                v_img = ImageOps.mirror(image)
            else:
                v_img = ImageOps.flip(image)

            if mode == "demo":
                r = detector_manager.predict_mock(
                    mid, v_img, conf=pre_conf, source_name=source_name, ground_truth=ground_truth
                )
            else:
                r = detector_manager.predict_one(
                    mid, v_img, conf=pre_conf, iou=0.65, imgsz=imgsz
                )
            total_ms += r["latency_ms"]
            if view == "orig":
                per_model_counts[mid] = sum(1 for d in r["detections"] if d["confidence"] >= conf)

            bxs, scrs, labs = [], [], []
            for d in r["detections"]:
                bxs.append(_invert_bbox(d["bbox"], view, w, h))
                scrs.append(float(d["confidence"]))
                labs.append(int(d["class_id"]))
            boxes_list.append(bxs)
            scores_list.append(scrs)
            labels_list.append(labs)
            weights_list.append(per_view_w)
            source_names.append(mid)

    wbf_iou = max(0.45, min(0.65, iou + 0.10))
    fused_raw = weighted_boxes_fusion(
        boxes_list=boxes_list,
        scores_list=scores_list,
        labels_list=labels_list,
        weights=weights_list,
        source_names=source_names,
        iou_thr=wbf_iou,
        skip_box_thr=0.01,
        max_det=100,
    )

    fused: list[dict[str, Any]] = []
    for item in fused_raw:
        if item["confidence"] < conf:
            continue
        cid = int(item["class_id"])
        cname = DEFECT_BY_ID[cid]["name"] if cid in DEFECT_BY_ID else f"class_{cid}"
        fused.append({
            "class_id": cid,
            "class_name": cname,
            "confidence": round(float(item["confidence"]), 4),
            "bbox": item["bbox"],
            "votes": item["votes"],
            "voted_by": item["voted_by"],
        })

    fused.sort(key=lambda d: (-d["confidence"], -d.get("votes", 1)))
    return fused, round(total_ms, 2), {
        "algorithm": "Weighted Boxes Fusion + TTA" if use_tta else "Weighted Boxes Fusion",
        "per_model_counts": per_model_counts,
        "min_votes": 2,
    }


def _inspect_single_image(
    image: Image.Image,
    source_name: str,
    engine: str,
    conf: float,
    iou: float,
    imgsz: int,
    mode: str,
    save_history: bool,
    ground_truth: list[dict[str, Any]] | None = None,
    batch_id: str | None = None,
) -> dict[str, Any]:
    w, h = image.size
    ensemble_meta = None
    if engine in ("Ensemble", "Ensemble-TTA"):
        raw_dets, latency_ms, ensemble_meta = _run_ensemble(
            image, conf, iou, imgsz, mode, source_name,
            use_tta=(engine == "Ensemble-TTA"),
            ground_truth=ground_truth,
        )
    else:
        if mode == "demo":
            r = detector_manager.predict_mock(
                engine, image, conf=conf, source_name=source_name, ground_truth=ground_truth
            )
        else:
            r = detector_manager.predict_one(engine, image, conf=conf, iou=iou, imgsz=imgsz)
        raw_dets = r["detections"]
        latency_ms = r["latency_ms"]

    enriched = _enrich_detections(raw_dets, w, h)
    counts = {d["name"]: 0 for d in DEFECT_KB}
    for d in enriched:
        counts[d["class_name"]] = counts.get(d["class_name"], 0) + 1

    verdict_info = evaluate_verdict(enriched)
    annotated = _draw_annotated(image, enriched)

    saved = None
    if save_history:
        saved = save_inspection(
            source_name=source_name,
            engine=engine,
            mode=mode,
            verdict_info=verdict_info,
            detections=enriched,
            counts=counts,
            latency_ms=latency_ms,
            conf=conf,
            iou=iou,
            image_width=w,
            image_height=h,
            original_image=image,
            annotated_image=annotated,
            batch_id=batch_id,
        )

    return {
        "id": saved["id"] if saved else None,
        "created_at": saved["created_at"] if saved else None,
        "source_name": source_name,
        "batch_id": batch_id,
        "engine": engine,
        "mode": mode,
        "verdict": verdict_info["verdict"],
        "verdict_info": verdict_info,
        "max_severity": verdict_info["max_severity"],
        "total_defects": len(enriched),
        "defect_types": sum(1 for v in counts.values() if v > 0),
        "avg_confidence": round(sum(d["confidence"] for d in enriched) / len(enriched), 4) if enriched else 0.0,
        "latency_ms": latency_ms,
        "conf_threshold": conf,
        "iou_threshold": iou,
        "image_width": w,
        "image_height": h,
        "counts": counts,
        "detections": enriched,
        "ground_truth": ground_truth,
        "ensemble_meta": ensemble_meta,
        "original_url": saved["original_url"] if saved else None,
        "annotated_url": saved["annotated_url"] if saved else None,
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "runtime": detector_manager.status()}


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    return {
        "defects": DEFECT_KB,
        "engines": [
            {
                "id": "Ensemble",
                "name": "Ensemble WBF (4 mô hình)",
                "badge": "Khuyên dùng · 58.1% mAP50:95",
                "desc": "Weighted Boxes Fusion 4 mô hình (D-FINE-n + YOLOv8n + YOLOv8s + YOLO26n), 77.5% TEST / 87.9% VAL (~58ms).",
            },
            {
                "id": "Ensemble-TTA",
                "name": "Ensemble WBF + TTA",
                "badge": "Chính xác tối đa · 78.3%",
                "desc": "WBF kết hợp lật đa hướng (TTA) giúp bắt tốt lỗi nhỏ open & vết ố stain (~120ms).",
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
                "badge": "Siêu nhanh · 104 FPS",
                "desc": "Best F1 mô hình đơn cao nhất (75.8%), 72.9% mAP@50, chỉ ~9.6ms/ảnh.",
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
                "badge": "Siêu nhẹ · 2.5M params",
                "desc": "Cải thiện mạnh lớp stain (+12.8%) & open (+5.9%), phù hợp triển khai nhẹ.",
            },
        ],
        "runtime": detector_manager.status(),
        "compare_app_url": os.environ.get("COMPARE_APP_URL", "http://127.0.0.1:8000"),
    }


@app.get("/api/guide")
def defect_guide() -> dict[str, Any]:
    """Return 8 PCB defect classes enriched with real sample image URLs from dataset."""
    test_samples = _load_samples("test")
    val_samples = _load_samples("val")
    pool = test_samples + val_samples

    out = []
    for kb in DEFECT_KB:
        examples = [s for s in pool if kb["name"] in s["classes"]][:4]
        out.append({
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
    return {"items": out}


@app.get("/api/samples/{split}")
def list_samples(
    split: str,
    class_filter: str = Query(default="all"),
    search: str = Query(default=""),
    limit: int = Query(default=24, ge=1, le=200),
) -> dict[str, Any]:
    items = _load_samples(split)
    if class_filter and class_filter != "all":
        items = [x for x in items if class_filter in x["classes"]]
    if search.strip():
        q = search.strip().lower()
        items = [x for x in items if q in x["name"].lower()]
    return {"split": split, "total": len(items), "items": items[:limit]}


@app.get("/api/samples/{split}/image/{filename}")
def get_sample_image(split: str, filename: str):
    if split not in ("test", "val"):
        raise HTTPException(status_code=400, detail="split không hợp lệ.")
    fp = _resolve_sample_image(split, filename)
    if not fp:
        raise HTTPException(status_code=404, detail="Không tìm thấy ảnh.")
    return FileResponse(fp)


@app.post("/api/inspect")
async def inspect_image(
    file: UploadFile | None = File(default=None),
    sample_split: str | None = Form(default=None),
    sample_name: str | None = Form(default=None),
    engine: str = Form(default="Ensemble"),
    conf: float = Form(default=0.25),
    iou: float = Form(default=0.45),
    imgsz: int = Form(default=640),
    mode: str = Form(default="live"),
    save_history: bool = Form(default=True),
) -> dict[str, Any]:
    if engine not in ("Ensemble", "Ensemble-TTA", "YOLO26n", "YOLOv8n", "YOLOv8s", "D-FINE-n"):
        engine = "Ensemble"
    conf = max(0.05, min(0.95, float(conf)))
    iou = max(0.05, min(0.95, float(iou)))
    imgsz = 640 if imgsz not in (320, 480, 640) else int(imgsz)
    mode = "demo" if mode == "demo" else "live"

    gt = None
    if file is not None and file.filename:
        raw = await file.read()
        try:
            image = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Ảnh tải lên không hợp lệ: {exc}")
        source_name = Path(file.filename).name
    elif sample_split and sample_name:
        fp = _resolve_sample_image(sample_split, sample_name)
        if not fp:
            raise HTTPException(status_code=404, detail="Không tìm thấy ảnh mẫu.")
        with Image.open(fp) as im:
            image = im.convert("RGB")
        source_name = fp.name
        m = next((s for s in _load_samples(sample_split) if s["name"] == fp.name), None)
        if m:
            gt = m["ground_truth"]
    else:
        raise HTTPException(status_code=400, detail="Vui lòng tải ảnh hoặc chọn ảnh mẫu PCB.")

    return _inspect_single_image(
        image=image,
        source_name=source_name,
        engine=engine,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        mode=mode,
        save_history=save_history,
        ground_truth=gt,
    )


@app.post("/api/batch")
async def inspect_batch(
    files: list[UploadFile] | None = File(default=None),
    sample_count: int = Form(default=0),
    sample_split: str = Form(default="test"),
    engine: str = Form(default="YOLO26n"),
    conf: float = Form(default=0.25),
    iou: float = Form(default=0.45),
    imgsz: int = Form(default=640),
    mode: str = Form(default="live"),
) -> dict[str, Any]:
    if engine not in ("Ensemble", "Ensemble-TTA", "YOLO26n", "YOLOv8n", "YOLOv8s", "D-FINE-n"):
        engine = "Ensemble"
    batch_id = f"batch_{uuid.uuid4().hex[:8]}"
    results = []

    if files:
        for f in files[:30]:
            if not f.filename:
                continue
            raw = await f.read()
            try:
                image = Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception:
                continue
            results.append(
                _inspect_single_image(
                    image=image,
                    source_name=Path(f.filename).name,
                    engine=engine,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    mode=mode,
                    save_history=True,
                    batch_id=batch_id,
                )
            )
    elif sample_count > 0:
        pool = list(_load_samples(sample_split if sample_split in ("test", "val") else "test"))
        rng = random.Random()
        chosen = rng.sample(pool, min(int(sample_count), len(pool), 25))
        for s in chosen:
            fp = _resolve_sample_image(s["split"], s["name"])
            if not fp:
                continue
            with Image.open(fp) as im:
                image = im.convert("RGB")
            results.append(
                _inspect_single_image(
                    image=image,
                    source_name=s["name"],
                    engine=engine,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    mode=mode,
                    save_history=True,
                    ground_truth=s["ground_truth"],
                    batch_id=batch_id,
                )
            )
    else:
        raise HTTPException(status_code=400, detail="Vui lòng tải nhiều ảnh hoặc chọn số lượng ảnh mẫu.")

    verdict_counts = {"PASS": 0, "WARNING": 0, "FAIL": 0}
    total_defects = 0
    for r in results:
        verdict_counts[r["verdict"]] = verdict_counts.get(r["verdict"], 0) + 1
        total_defects += r["total_defects"]

    return {
        "batch_id": batch_id,
        "engine": engine,
        "total_images": len(results),
        "total_defects": total_defects,
        "verdict_counts": verdict_counts,
        "pass_rate": round(verdict_counts["PASS"] / len(results) * 100, 1) if results else 0.0,
        "items": results,
    }


@app.get("/api/analytics")
def analytics() -> dict[str, Any]:
    return get_analytics()


@app.get("/api/inspections")
def inspections_list(
    limit: int = Query(default=200, ge=1, le=1000),
    search: str = Query(default=""),
    verdict: str = Query(default="all"),
    engine: str = Query(default="all"),
    defect_class: str = Query(default="all"),
) -> dict[str, Any]:
    items = list_inspections(
        limit=limit,
        search=search or None,
        verdict=verdict,
        engine=engine,
        defect_class=defect_class,
    )
    return {"total": len(items), "items": items}


@app.get("/api/inspections/export/csv")
def export_all_csv():
    items = list_inspections(limit=1000)
    return Response(
        content="\ufeff" + export_csv(items),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="pcb_aoi_inspections.csv"'},
    )


@app.get("/api/inspections/{rid}")
def inspection_detail(rid: str) -> dict[str, Any]:
    rec = get_inspection(rid)
    if not rec:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiếu kiểm tra.")
    return rec


@app.get("/api/inspections/{rid}/image/{kind}")
def inspection_image(rid: str, kind: str):
    rec = get_inspection(rid)
    if not rec:
        raise HTTPException(status_code=404, detail="Không tìm thấy bản ghi.")
    rel = rec.get("original_path") if kind == "original" else rec.get("annotated_path")
    if not rel:
        raise HTTPException(status_code=404, detail="Không có ảnh.")
    fp = ROOT / rel
    if not fp.is_file():
        raise HTTPException(status_code=404, detail="File ảnh không tồn tại.")
    return FileResponse(fp)


@app.get("/api/inspections/{rid}/export/{fmt}")
def export_single(rid: str, fmt: str):
    rec = get_inspection(rid)
    if not rec:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiếu kiểm tra.")
    if fmt == "pdf":
        p = create_single_pdf(rec)
        return FileResponse(p, media_type="application/pdf", filename=f"pcb_aoi_{rid}.pdf")
    if fmt == "json":
        return JSONResponse(
            content=rec,
            headers={"Content-Disposition": f'attachment; filename="pcb_aoi_{rid}.json"'},
        )
    if fmt == "csv":
        return Response(
            content="\ufeff" + export_csv([rec]),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="pcb_aoi_{rid}.csv"'},
        )
    raise HTTPException(status_code=400, detail="Định dạng hỗ trợ: pdf, json, csv.")


@app.delete("/api/inspections/{rid}")
def remove_inspection(rid: str) -> dict[str, Any]:
    ok = delete_inspection(rid)
    if not ok:
        raise HTTPException(status_code=404, detail="Không tìm thấy bản ghi.")
    return {"deleted": True, "id": rid}


DIST_DIR = APP_DIR / "frontend" / "dist"
if (DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")


@app.get("/{full_path:path}")
def spa_fallback(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API not found")
    cand = DIST_DIR / full_path
    if full_path and cand.is_file():
        return FileResponse(cand)
    idx = DIST_DIR / "index.html"
    if idx.is_file():
        return FileResponse(idx)
    return JSONResponse({"message": "PCB AOI App backend running on port 8001", "docs": "/docs"})
