from __future__ import annotations

import io
import json
import os
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .benchmark import run_unified_benchmark
from .config import (
    CLASS_ID_TO_NAME,
    COMPARISON_ASSETS_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    PCB_CLASSES,
    ROOT,
    WEB_DIR,
)
from .detectors import build_comparison_summary, detector_manager
from .history_db import (
    delete_comparison,
    get_comparison,
    get_legacy_inspections_count,
    init_db,
    list_comparisons,
    save_comparison,
)
from .metrics import (
    list_plot_artifacts,
    load_all_training,
    load_unified_benchmark,
)
from .reports import (
    create_benchmark_markdown,
    create_comparison_pdf,
    export_csv,
    export_markdown,
)

app = FastAPI(
    title="PCB-IND AI Model Comparison Lab",
    version="1.0.0",
    description="Web platform comparing 4 AI models (YOLO26n, YOLOv8n, YOLOv8s, D-FINE-n) on PCB-IND v4.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()

# Background benchmark job state
_bench_state: dict[str, Any] = {
    "running": False,
    "progress": 0.0,
    "message": "Chưa chạy trong phiên này",
    "error": None,
}
_bench_lock = threading.Lock()

# Cache sample dataset metadata
_sample_cache: dict[str, list[dict[str, Any]]] = {}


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


def _get_split_samples(split: str) -> list[dict[str, Any]]:
    if split not in ("test", "val"):
        raise HTTPException(status_code=400, detail="split phải là 'test' hoặc 'val'.")
    if split in _sample_cache:
        return _sample_cache[split]

    ann_path, img_root = _resolve_sample_sources(split)
    if not ann_path.is_file():
        return []
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for a in data.get("annotations", []):
        img_id = int(a["image_id"])
        x, y, w, h = [float(v) for v in a["bbox"]]
        cid = int(a["category_id"])
        anns_by_img.setdefault(img_id, []).append({
            "class_id": cid,
            "class_name": CLASS_ID_TO_NAME.get(cid, f"class_{cid}"),
            "bbox": [round(x, 2), round(y, 2), round(x + w, 2), round(y + h, 2)],
        })

    items: list[dict[str, Any]] = []
    for im in data.get("images", []):
        img_id = int(im["id"])
        file_name = str(im["file_name"])
        full_path = img_root / file_name
        if not full_path.is_file():
            continue
        gt = anns_by_img.get(img_id, [])
        classes_present = sorted({g["class_name"] for g in gt})
        items.append({
            "image_id": img_id,
            "name": Path(file_name).name,
            "file_name": file_name,
            "split": split,
            "width": int(im["width"]),
            "height": int(im["height"]),
            "gt_count": len(gt),
            "classes": classes_present,
            "ground_truth": gt,
            "url": f"/api/samples/{split}/image/{Path(file_name).name}",
        })
    _sample_cache[split] = items
    return items


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "models": detector_manager.status()}


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    training = load_all_training()
    benchmark = load_unified_benchmark()
    artifacts = list_plot_artifacts()
    history_items = list_comparisons(limit=500)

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
            "weights_exists": Path(s["weights_path"]).is_file(),
        })

    return {
        "dataset": {
            "name": "PCB-IND v4",
            "num_classes": len(PCB_CLASSES),
            "classes": PCB_CLASSES,
            "resolution": "300 × 300 px (ROI patches, resized 640 × 640)",
            "splits": {
                "train": len(list((ROOT / "YOLO" / "images" / "train").glob("*.jpg"))) or 3833,
                "val": len(list((ROOT / "YOLO" / "images" / "val").glob("*.jpg"))) or 478,
                "test": len(list((ROOT / "YOLO" / "images" / "test").glob("*.jpg"))) or 478,
            },
        },
        "runtime": detector_manager.status(),
        "models": specs,
        "training": training,
        "benchmark": benchmark,
        "artifacts": artifacts,
        "stats": {
            "saved_comparisons": len(history_items),
            "legacy_inspections": get_legacy_inspections_count(),
        },
        "pcb_app_url": os.environ.get("PCB_APP_URL", "http://127.0.0.1:8001"),
    }


@app.get("/api/training")
def get_training() -> dict[str, Any]:
    return {"training": load_all_training(), "artifacts": list_plot_artifacts()}


@app.get("/api/benchmark")
def get_benchmark() -> dict[str, Any]:
    return {
        "benchmark": load_unified_benchmark(),
        "job": _bench_state,
    }


@app.get("/api/benchmark/export/{fmt}")
def export_benchmark(fmt: str):
    bench = load_unified_benchmark()
    if not bench:
        raise HTTPException(status_code=404, detail="Chưa có dữ liệu benchmark hợp nhất.")
    if fmt == "json":
        return JSONResponse(
            content=bench,
            headers={"Content-Disposition": 'attachment; filename="pcb_ind_unified_benchmark.json"'},
        )
    if fmt == "md":
        return PlainTextResponse(
            content=create_benchmark_markdown(bench),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="pcb_ind_unified_benchmark.md"'},
        )
    raise HTTPException(status_code=400, detail="Định dạng phải là json hoặc md.")


@app.post("/api/benchmark/run")
def trigger_benchmark(splits: str = Query(default="test,val")) -> dict[str, Any]:
    with _bench_lock:
        if _bench_state["running"]:
            return {"started": False, "job": _bench_state}
        _bench_state["running"] = True
        _bench_state["progress"] = 0.01
        _bench_state["message"] = "Đang khởi tạo benchmark..."
        _bench_state["error"] = None

    split_tuple = tuple(s.strip() for s in splits.split(",") if s.strip() in ("test", "val"))
    if not split_tuple:
        split_tuple = ("test", "val")

    def _worker() -> None:
        try:
            def _cb(p: float, msg: str) -> None:
                with _bench_lock:
                    _bench_state["progress"] = round(p, 3)
                    _bench_state["message"] = msg

            run_unified_benchmark(split_tuple, progress_cb=_cb)
            with _bench_lock:
                _bench_state["running"] = False
                _bench_state["progress"] = 1.0
                _bench_state["message"] = "Hoàn tất benchmark hợp nhất!"
        except Exception as exc:
            with _bench_lock:
                _bench_state["running"] = False
                _bench_state["error"] = str(exc)
                _bench_state["message"] = f"Lỗi: {exc}"

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return {"started": True, "job": _bench_state}


@app.get("/api/samples/{split}")
def list_samples(
    split: str,
    class_filter: str = Query(default="all"),
    search: str = Query(default=""),
    limit: int = Query(default=48, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    all_items = _get_split_samples(split)
    filtered = all_items
    if class_filter and class_filter != "all":
        filtered = [x for x in filtered if class_filter in x["classes"]]
    if search.strip():
        q = search.strip().lower()
        filtered = [x for x in filtered if q in x["name"].lower()]
    # Prioritize multi-defect images first if unfiltered
    if class_filter == "all" and not search.strip():
        filtered = sorted(filtered, key=lambda x: (-x["gt_count"], x["name"]))
    page = filtered[offset : offset + limit]
    return {"split": split, "total": len(filtered), "items": page}


@app.get("/api/samples/{split}/image/{filename}")
def get_sample_image(split: str, filename: str):
    if split not in ("test", "val"):
        raise HTTPException(status_code=400, detail="split không hợp lệ.")
    path = _resolve_sample_image(split, filename)
    if not path:
        raise HTTPException(status_code=404, detail="Không tìm thấy ảnh mẫu.")
    return FileResponse(path)


@app.get("/api/artifacts/{model_id}/{split}/{filename}")
def get_artifact_file(model_id: str, split: str, filename: str):
    if model_id not in MODEL_SPECS:
        raise HTTPException(status_code=404, detail="Không tìm thấy mô hình.")
    spec = MODEL_SPECS[model_id]
    base_dir = spec.get("test_dir") if split == "test" else spec.get("run_dir")
    if not base_dir:
        raise HTTPException(status_code=404, detail="Không có thư mục artifacts cho split này.")
    safe_name = Path(filename).name
    if not (safe_name.endswith(".svg") or safe_name.endswith(".jpg") or safe_name.endswith(".png")):
        raise HTTPException(status_code=400, detail="Định dạng file không được phép.")
    path = Path(base_dir) / safe_name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy file artifact.")
    return FileResponse(path)


@app.post("/api/compare")
async def compare_models(
    file: UploadFile | None = File(default=None),
    sample_split: str | None = Form(default=None),
    sample_name: str | None = Form(default=None),
    conf: float = Form(default=0.25),
    iou: float = Form(default=0.45),
    imgsz: int = Form(default=640),
    mode: str = Form(default="live"),  # "live" | "demo"
    save_history: bool = Form(default=True),
) -> dict[str, Any]:
    conf = max(0.01, min(0.99, float(conf)))
    iou = max(0.05, min(0.95, float(iou)))
    imgsz = 640 if imgsz not in (320, 480, 512, 640, 800, 960) else int(imgsz)
    mode = "demo" if mode == "demo" else "live"

    ground_truth: list[dict[str, Any]] | None = None
    source_type = "upload"
    split_name: str | None = None

    if file is not None and file.filename:
        raw = await file.read()
        try:
            image = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Ảnh tải lên không hợp lệ: {exc}")
        source_name = Path(file.filename).name
    elif sample_split and sample_name:
        if sample_split not in ("test", "val"):
            raise HTTPException(status_code=400, detail="sample_split không hợp lệ.")
        safe_name = Path(sample_name).name
        sample_path = _resolve_sample_image(sample_split, safe_name)
        if not sample_path:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy ảnh mẫu: {safe_name}")
        with Image.open(sample_path) as img:
            image = img.convert("RGB")
        source_name = safe_name
        source_type = "dataset_sample"
        split_name = sample_split
        # Attach GT if available
        samples = _get_split_samples(sample_split)
        match = next((s for s in samples if s["name"] == safe_name), None)
        if match:
            ground_truth = match["ground_truth"]
    else:
        raise HTTPException(status_code=400, detail="Vui lòng tải ảnh lên hoặc chọn ảnh mẫu từ bộ dữ liệu.")

    w, h = image.size
    model_results: dict[str, Any] = {}

    for mid in MODEL_ORDER:
        if mode == "demo":
            model_results[mid] = detector_manager.predict_mock(
                mid, image, conf=conf, source_name=source_name, ground_truth=ground_truth
            )
        else:
            try:
                model_results[mid] = detector_manager.predict_one(
                    mid, image, conf=conf, iou=iou, imgsz=imgsz
                )
            except Exception as exc:
                # Graceful fallback with clear error flag
                mock = detector_manager.predict_mock(
                    mid, image, conf=conf, source_name=source_name, ground_truth=ground_truth
                )
                mock["error"] = f"Lỗi chạy mô hình thật (đã chuyển sang demo): {exc}"
                model_results[mid] = mock

    summary = build_comparison_summary(model_results, ground_truth=ground_truth, iou_thresh=iou)

    saved_meta = None
    if save_history:
        saved_meta = save_comparison(
            source_name=source_name,
            source_type=source_type,
            mode=mode,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            image_width=w,
            image_height=h,
            model_results=model_results,
            summary=summary,
            ground_truth=ground_truth,
            split_name=split_name,
            original_image=image,
        )

    return {
        "id": saved_meta["id"] if saved_meta else None,
        "created_at": saved_meta["created_at"] if saved_meta else None,
        "source_name": source_name,
        "source_type": source_type,
        "split_name": split_name,
        "mode": mode,
        "conf_threshold": conf,
        "iou_threshold": iou,
        "imgsz": imgsz,
        "image_width": w,
        "image_height": h,
        "original_image_url": (
            saved_meta["original_image_url"]
            if saved_meta
            else (f"/api/samples/{split_name}/image/{source_name}" if split_name else None)
        ),
        "models": model_results,
        "summary": summary,
        "ground_truth": ground_truth,
    }


@app.get("/api/comparisons")
def get_comparisons(
    limit: int = Query(default=100, ge=1, le=500),
    search: str = Query(default=""),
    mode: str = Query(default="all"),
) -> dict[str, Any]:
    items = list_comparisons(limit=limit, search=search or None, mode=mode)
    return {"total": len(items), "items": items}


@app.get("/api/comparisons/export/csv")
def export_all_comparisons_csv():
    items = list_comparisons(limit=500)
    csv_text = export_csv(items)
    # UTF-8 BOM for proper Excel Vietnamese display
    return Response(
        content="\ufeff" + csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="pcb_ai_comparisons.csv"'},
    )


@app.get("/api/comparisons/{record_id}")
def get_comparison_detail(record_id: str) -> dict[str, Any]:
    rec = get_comparison(record_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên so sánh.")
    return rec


@app.get("/api/comparisons/{record_id}/image")
def get_comparison_image(record_id: str):
    rec = get_comparison(record_id)
    if not rec or not rec.get("original_image_path"):
        raise HTTPException(status_code=404, detail="Không tìm thấy ảnh.")
    path = ROOT / rec["original_image_path"]
    if not path.is_file():
        path = COMPARISON_ASSETS_DIR / record_id / "original.jpg"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File ảnh không tồn tại.")
    return FileResponse(path)


@app.get("/api/comparisons/{record_id}/export/{fmt}")
def export_single_comparison(record_id: str, fmt: str):
    rec = get_comparison(record_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên so sánh.")
    if fmt == "json":
        return JSONResponse(
            content=rec,
            headers={"Content-Disposition": f'attachment; filename="comparison_{record_id}.json"'},
        )
    if fmt == "md":
        return PlainTextResponse(
            content=export_markdown(rec),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="comparison_{record_id}.md"'},
        )
    if fmt == "csv":
        return Response(
            content="\ufeff" + export_csv([rec]),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="comparison_{record_id}.csv"'},
        )
    if fmt == "pdf":
        pdf_path = create_comparison_pdf(rec)
        return FileResponse(
            pdf_path,
            media_type="application/pdf",
            filename=f"comparison_{record_id}.pdf",
        )
    raise HTTPException(status_code=400, detail="Định dạng xuất hỗ trợ: pdf, csv, md, json.")


@app.delete("/api/comparisons/{record_id}")
def remove_comparison(record_id: str) -> dict[str, Any]:
    ok = delete_comparison(record_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên so sánh để xóa.")
    return {"deleted": True, "id": record_id}


# Serve built React frontend in production mode
DIST_DIR = WEB_DIR / "frontend" / "dist"
if (DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")


@app.get("/{full_path:path}")
def spa_fallback(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found")
    candidate = DIST_DIR / full_path
    if full_path and candidate.is_file():
        return FileResponse(candidate)
    index_file = DIST_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)
    return JSONResponse({
        "message": "Backend FastAPI đang chạy! Chạy frontend dev server hoặc build `web_compare/frontend`.",
        "docs": "/docs",
    })
