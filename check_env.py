"""Environment diagnostics script for the PCB-IND v4 AI Platform.

Usage:
    .venv\\Scripts\\python.exe check_env.py
"""

from __future__ import annotations

import importlib
import json
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _ok(msg: str) -> None:
    print(f"  [OK]   {msg}")


def _warn(msg: str) -> None:
    print(f"  [WARN] {msg}")


def _fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def main() -> int:
    failures = 0

    print("=" * 68)
    print(" PCB-IND v4 — KIỂM TRA MÔI TRƯỜNG HOÀN CHỈNH (ENVIRONMENT DOCTOR)")
    print("=" * 68)
    print(f"Workspace : {ROOT}")
    print(f"OS        : {platform.platform()}")
    print(f"Python    : {sys.version.split()[0]} ({sys.executable})")

    # 1. Python Packages
    print("\n1. Thư viện Python cốt lõi:")
    required = [
        ("torch", "PyTorch"),
        ("torchvision", "TorchVision"),
        ("ultralytics", "Ultralytics YOLO"),
        ("cv2", "OpenCV"),
        ("PIL", "Pillow"),
        ("numpy", "NumPy"),
        ("pandas", "Pandas"),
        ("yaml", "PyYAML"),
        ("faster_coco_eval", "faster-coco-eval"),
        ("fastapi", "FastAPI"),
        ("uvicorn", "Uvicorn"),
        ("multipart", "python-multipart"),
        ("reportlab", "ReportLab PDF"),
        ("httpx", "HTTPX"),
    ]
    for mod, label in required:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "installed")
            _ok(f"{label:<20} ({ver})")
        except Exception as exc:
            _fail(f"{label:<20} -> {exc}")
            failures += 1

    # Optional: Streamlit (legacy app/main.py)
    try:
        st = importlib.import_module("streamlit")
        _ok(f"{'Streamlit (legacy)':<20} ({getattr(st, '__version__', 'installed')})")
    except Exception:
        _warn("Streamlit (legacy app/main.py) chưa cài — 2 web FastAPI+React không cần gói này.")

    # 2. GPU / CUDA
    print("\n2. Tăng tốc phần cứng (CUDA / GPU):")
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            _ok(f"CUDA khả dụng | {gpu_name} ({vram_gb:.1f} GB VRAM) | torch {torch.__version__}")
        else:
            _warn("CUDA không khả dụng — hệ thống sẽ chạy suy luận trên CPU.")
    except Exception as exc:
        _fail(f"Lỗi kiểm tra CUDA: {exc}")
        failures += 1

    # 3. Node / npm
    print("\n3. Công cụ Frontend (Node.js / npm):")
    for tool in ("node", "npm"):
        p = shutil.which(tool)
        if p:
            _ok(f"{tool:<8} -> {p}")
        else:
            _fail(f"Không tìm thấy {tool} trong PATH")
            failures += 1

    # 4. Trained Model Weights
    print("\n4. Trọng số 3 mô hình AI & cấu hình:")
    weights = [
        ("YOLO26n best.pt", ROOT / "results/yolo26/pcb_yolo26n_100e/weights/best.pt"),
        ("YOLOv8n best.pt", ROOT / "results/yolov8/pcb_yolov8n_100e/weights/best.pt"),
        ("D-FINE-n best_stg2.pth", ROOT / "results/dfine/pcb_dfine_n_100e/best_stg2.pth"),
        ("D-FINE-n config", ROOT / "external/DFINE/configs/dfine/custom/pcb_dfine_n_100e.yml"),
        ("classes.json", ROOT / "classes.json"),
    ]
    for label, p in weights:
        if p.is_file():
            sz = p.stat().st_size / (1024 * 1024)
            _ok(f"{label:<24} ({sz:.2f} MB)")
        else:
            _fail(f"Thiếu {label}: {p}")
            failures += 1

    # 5. Dataset & Unified Benchmark
    print("\n5. Dữ liệu PCB-IND v4 & Benchmark hợp nhất:")
    for split in ("train", "val", "test"):
        img_dir = ROOT / "COCO/images" / split
        ann = ROOT / "COCO_DFINE/annotations" / f"{split}.json"
        if img_dir.is_dir() and ann.is_file():
            cnt = len(list(img_dir.glob("*.jpg")))
            _ok(f"Split {split.upper():<5}: {cnt:>4} ảnh + annotation JSON")
        else:
            _fail(f"Thiếu dữ liệu split {split}")
            failures += 1

    bench_path = ROOT / "results/comparison/unified_benchmark.json"
    if bench_path.is_file():
        b = json.loads(bench_path.read_text(encoding="utf-8"))
        _ok(f"Unified Benchmark: tạo lúc {b.get('generated_at')} ({b.get('gpu_name')})")
    else:
        _warn("Chưa có results/comparison/unified_benchmark.json (chạy: python -m web_compare.backend.benchmark)")

    # 6. Built Frontends
    print("\n6. Trạng thái 2 ứng dụng Web:")
    apps = [
        ("Web So sánh 3 AI (port 8000)", ROOT / "web_compare/frontend/dist/index.html"),
        ("Web Phân biệt PCB (port 8001)", ROOT / "web_pcb_app/frontend/dist/index.html"),
    ]
    for label, idx in apps:
        if idx.is_file():
            _ok(f"{label:<32} -> Frontend đã build sẵn")
        else:
            _fail(f"{label:<32} -> Chưa build ({idx})")
            failures += 1

    print("\n" + "=" * 68)
    if failures == 0:
        print(" KẾT QUẢ: MÔI TRƯỜNG SẴN SÀNG 100% (0 LỖI)")
    else:
        print(f" KẾT QUẢ: PHÁT HIỆN {failures} LỖI — VUI LÒNG CHẠY .\\setup_env.ps1")
    print("=" * 68)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
