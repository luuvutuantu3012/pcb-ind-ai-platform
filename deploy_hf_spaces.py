"""
One-command permanent 24/7 Cloud deployment for BOTH PCB-IND web apps
onto Hugging Face Spaces (Free CPU Basic: 2 vCPU, 16 GB RAM, Docker SDK).

Usage:
    $env:HF_TOKEN = "hf_xxxxxxxxx"
    .\.venv\Scripts\python.exe deploy_hf_spaces.py
"""
from __future__ import annotations

import getpass
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def ensure_hf_hub():
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        import subprocess
        print("[Setup] Installing huggingface_hub...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])


def copy_item(src: Path, dst: Path, ignore_patterns=None):
    if not src.exists():
        raise FileNotFoundError(f"Missing required asset: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*(ignore_patterns or [])))
    else:
        shutil.copy2(src, dst)


def stage_compare_space(stage_dir: Path, aoi_url: str):
    readme = f"""---
title: PCB-IND AI Compare Lab
emoji: 🔬
colorFrom: cyan
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# PCB-IND AI Compare Lab (4 Models + Ensemble WBF)

Permanent 24/7 interactive AI platform comparing **YOLO26n**, **YOLOv8n**, **YOLOv8s**, **D-FINE-n**, and **Ensemble WBF (4 models)** on the PCB-IND v4 dataset.

- Companion AOI App: {aoi_url}
- GitHub: https://github.com/luuvutuantu3012/pcb-ind-ai-platform
"""
    (stage_dir / "README.md").write_text(readme, encoding="utf-8")
    copy_item(ROOT / "Dockerfile.compare", stage_dir / "Dockerfile")
    copy_item(ROOT / "requirements-deploy.txt", stage_dir / "requirements-deploy.txt")
    copy_item(ROOT / "classes.json", stage_dir / "classes.json")
    copy_item(ROOT / "demo_samples", stage_dir / "demo_samples")
    copy_item(ROOT / "external/DFINE/src", stage_dir / "external/DFINE/src", ["__pycache__", "*.pyc"])
    copy_item(ROOT / "external/DFINE/configs", stage_dir / "external/DFINE/configs")
    copy_item(ROOT / "web_compare/backend", stage_dir / "web_compare/backend", ["__pycache__", "*.pyc"])
    copy_item(ROOT / "web_compare/frontend", stage_dir / "web_compare/frontend", ["node_modules", "dist", ".vite"])
    copy_item(ROOT / "results/comparison/unified_benchmark.json", stage_dir / "results/comparison/unified_benchmark.json")

    opt_ignore = ["checkpoint*.pth", "epoch*.pt", "last*.pt", "last*.pth", "train_batch*.jpg", "val_batch*.jpg", "labels.jpg", "summary", "eval"]
    for sub in [
        "results/yolo26/pcb_yolo26n_opt_v2",
        "results/yolov8/pcb_yolov8n_opt_v2",
        "results/yolov8/pcb_yolov8s_opt_v2",
        "results/dfine/pcb_dfine_n_opt_v2",
    ]:
        copy_item(ROOT / sub, stage_dir / sub, opt_ignore)


def stage_aoi_space(stage_dir: Path, compare_url: str):
    readme = f"""---
title: PCB AOI Defect Inspector
emoji: 🛠️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# PCB AOI Defect Inspector (6 Engines + Ensemble WBF)

Permanent 24/7 industrial PCB optical inspection app supporting 8 defect classes, single & batch inspection, mobile camera capture, Vietnamese defect guide, QA analytics, and PDF/CSV export.

- Companion Compare Lab: {compare_url}
- GitHub: https://github.com/luuvutuantu3012/pcb-ind-ai-platform
"""
    (stage_dir / "README.md").write_text(readme, encoding="utf-8")
    copy_item(ROOT / "Dockerfile.pcb_app", stage_dir / "Dockerfile")
    copy_item(ROOT / "requirements-deploy.txt", stage_dir / "requirements-deploy.txt")
    copy_item(ROOT / "classes.json", stage_dir / "classes.json")
    copy_item(ROOT / "demo_samples", stage_dir / "demo_samples")
    copy_item(ROOT / "external/DFINE/src", stage_dir / "external/DFINE/src", ["__pycache__", "*.pyc"])
    copy_item(ROOT / "external/DFINE/configs", stage_dir / "external/DFINE/configs")
    for fn in ("config.py", "detectors.py", "wbf.py"):
        copy_item(ROOT / "web_compare/backend" / fn, stage_dir / "web_compare/backend" / fn)
    copy_item(ROOT / "web_pcb_app/backend", stage_dir / "web_pcb_app/backend", ["__pycache__", "*.pyc"])
    copy_item(ROOT / "web_pcb_app/frontend", stage_dir / "web_pcb_app/frontend", ["node_modules", "dist", ".vite"])
    for wt in [
        "results/yolo26/pcb_yolo26n_opt_v2/weights/best.pt",
        "results/yolov8/pcb_yolov8n_opt_v2/weights/best.pt",
        "results/yolov8/pcb_yolov8s_opt_v2/weights/best.pt",
        "results/dfine/pcb_dfine_n_opt_v2/best_stg1.pth",
    ]:
        copy_item(ROOT / wt, stage_dir / wt)


def main():
    ensure_hf_hub()
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        token = getpass.getpass("Nhap Hugging Face Write Token (hf_...): ").strip()
    if not token.startswith("hf_"):
        print("[ERROR] Token khong hop le (phai bat dau bang 'hf_').")
        sys.exit(1)

    api = HfApi(token=token)
    me = api.whoami()
    username = me["name"]
    slug_user = username.lower().replace("_", "-")

    repo_compare = f"{username}/pcb-ai-compare"
    repo_aoi = f"{username}/pcb-aoi-inspector"
    url_compare = f"https://{slug_user}-pcb-ai-compare.hf.space"
    url_aoi = f"https://{slug_user}-pcb-aoi-inspector.hf.space"

    print(f"[1/4] Dang nhap thanh cong tai khoan Hugging Face: {username}")

    for repo_id, env_key, env_val in [
        (repo_compare, "PCB_APP_URL", url_aoi),
        (repo_aoi, "COMPARE_APP_URL", url_compare),
    ]:
        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="docker",
            exist_ok=True,
            private=False,
        )
        api.add_space_variable(repo_id=repo_id, key=env_key, value=env_val)
        print(f"      -> Da tao/cap nhat Space: https://huggingface.co/spaces/{repo_id}")

    with tempfile.TemporaryDirectory(prefix="hf_deploy_") as tmp:
        tmp_path = Path(tmp)
        dir_cmp = tmp_path / "compare"
        dir_aoi = tmp_path / "aoi"
        dir_cmp.mkdir()
        dir_aoi.mkdir()

        print("[2/4] Dang dong goi & tai Web 1 (PCB-IND AI Compare Lab) len Hugging Face Spaces...")
        stage_compare_space(dir_cmp, url_aoi)
        api.upload_folder(
            folder_path=str(dir_cmp),
            repo_id=repo_compare,
            repo_type="space",
            commit_message="Deploy permanent PCB-IND AI Compare Lab (4 Opt V2 Models + WBF)",
        )

        print("[3/4] Dang dong goi & tai Web 2 (PCB AOI Defect Inspector) len Hugging Face Spaces...")
        stage_aoi_space(dir_aoi, url_compare)
        api.upload_folder(
            folder_path=str(dir_aoi),
            repo_id=repo_aoi,
            repo_type="space",
            commit_message="Deploy permanent PCB AOI Inspector (6 Engines + WBF)",
        )

    print("\n" + "=" * 76)
    print("  [4/4] HOAN TAT! 2 TRANG WEB DANG BUILD CLOUD 24/7 (MAT ~4-6 PHUT):")
    print("=" * 76)
    print(f"  1. Web So sanh 4 Mo hinh AI : {url_compare}")
    print(f"     (Theo doi build)         : https://huggingface.co/spaces/{repo_compare}")
    print(f"  2. Ung dung PCB AOI         : {url_aoi}")
    print(f"     (Theo doi build)         : https://huggingface.co/spaces/{repo_aoi}")
    print("=" * 76)


if __name__ == "__main__":
    main()
