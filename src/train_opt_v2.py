"""Unified V2 training launcher for YOLO26n, YOLOv8n, and D-FINE-n on YOLO_OPT_V2 / COCO_DFINE_OPT_V2.

Usage examples:
    .venv\\Scripts\\python.exe src\\train_opt_v2.py --model yolo26n
    .venv\\Scripts\\python.exe src\\train_opt_v2.py --model yolov8n
    .venv\\Scripts\\python.exe src\\train_opt_v2.py --model dfine
    .venv\\Scripts\\python.exe src\\train_opt_v2.py --model all --epochs 60
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
YOLO_DATA = ROOT / "YOLO_OPT_V2" / "data.yaml"
HYP_YAML = ROOT / "configs" / "hyp_yolo_opt_v2.yaml"


def train_yolo(model_key: str, mode: str = "finetune", epochs: int | None = None, batch: int | None = None) -> None:
    from ultralytics import YOLO

    if not YOLO_DATA.is_file():
        raise FileNotFoundError(f"Chưa có {YOLO_DATA}. Hãy chạy: python src/build_opt_v2_dataset.py")

    hyp = yaml.safe_load(HYP_YAML.read_text(encoding="utf-8"))
    if epochs is not None:
        hyp["epochs"] = int(epochs)
    if batch is not None:
        hyp["batch"] = int(batch)

    if model_key == "yolo26n":
        init_weights = (
            ROOT / "results/yolo26/pcb_yolo26n_100e/weights/best.pt"
            if mode == "finetune"
            else ROOT / "yolo26n.pt"
        )
        project = ROOT / "results/yolo26"
        name = "pcb_yolo26n_opt_v2"
    elif model_key == "yolov8n":
        init_weights = (
            ROOT / "results/yolov8/pcb_yolov8n_100e/weights/best.pt"
            if mode == "finetune"
            else ROOT / "yolov8n.pt"
        )
        project = ROOT / "results/yolov8"
        name = "pcb_yolov8n_opt_v2"
    elif model_key == "yolov8s":
        init_weights = ROOT / "yolov8s.pt"
        project = ROOT / "results/yolov8"
        name = "pcb_yolov8s_opt_v2"
        mode = "scratch"
    else:
        raise ValueError(f"Unknown YOLO model: {model_key}")

    if mode == "scratch":
        hyp["optimizer"] = "auto"
        hyp["lr0"] = 0.01
        hyp["epochs"] = epochs or 100
        hyp["patience"] = 25

    print("=" * 66)
    print(f" TRAIN {model_key.upper()} OPT_V2 ({mode}) | init={init_weights.name}")
    print(f" data={YOLO_DATA} | epochs={hyp['epochs']} | batch={hyp['batch']} | lr0={hyp['lr0']}")
    print("=" * 66)

    model = YOLO(str(init_weights))
    model.train(
        data=str(YOLO_DATA),
        device=0,
        project=str(project),
        name=name,
        exist_ok=True,
        **hyp,
    )


def train_dfine(mode: str = "finetune") -> None:
    cfg = ROOT / "external/DFINE/configs/dfine/custom/pcb_dfine_n_opt_v2.yml"
    train_py = ROOT / "external/DFINE/train.py"
    tuning_ckpt = (
        ROOT / "results/dfine/pcb_dfine_n_100e/best_stg2.pth"
        if mode == "finetune"
        else ROOT / "weights/dfine/dfine_n_coco.pth"
    )
    cmd = [
        sys.executable,
        str(train_py),
        "-c",
        str(cfg),
        "--use-amp",
        "--seed=42",
        "-t",
        str(tuning_ckpt),
    ]
    print("=" * 66)
    print(f" TRAIN D-FINE-n OPT_V2 ({mode}) | tuning={tuning_ckpt.name}")
    print(" CMD:", " ".join(cmd))
    print("=" * 66)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "external/DFINE")
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PCB-IND v4 Optimized V2 models")
    parser.add_argument("--model", choices=["yolo26n", "yolov8n", "yolov8s", "dfine", "all"], default="yolo26n")
    parser.add_argument("--mode", choices=["finetune", "scratch"], default="finetune")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    args = parser.parse_args()

    targets = ["yolo26n", "yolov8n", "dfine"] if args.model == "all" else [args.model]
    for t in targets:
        if t in ("yolo26n", "yolov8n", "yolov8s"):
            train_yolo(t, mode=args.mode, epochs=args.epochs, batch=args.batch)
        else:
            train_dfine(mode=args.mode)


if __name__ == "__main__":
    main()
