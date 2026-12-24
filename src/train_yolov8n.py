
from pathlib import Path
import sys


# ==========================================
# PCB-IND - YOLOv8n TRAINING
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_YAML = ROOT / "configs" / "pcb_yolov8n.yaml"
RESULTS_DIR = ROOT / "results" / "yolov8"

RUN_NAME = "pcb_yolov8n_100e"

# Training configuration
EPOCHS = 100
IMAGE_SIZE = 640
BATCH_SIZE = 8
WORKERS = 2
SEED = 42
PATIENCE = 30


def main():
    print("=" * 60)
    print("PCB-IND - YOLOv8n TRAINING")
    print("=" * 60)

    # Check dataset configuration
    if not DATA_YAML.is_file():
        raise FileNotFoundError(
            f"Dataset config not found: {DATA_YAML}"
        )

    # Check dependencies
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency. Check PyTorch and Ultralytics."
        ) from exc

    print("Python:", sys.version)
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is not available. Training cancelled."
        )

    print("GPU:", torch.cuda.get_device_name(0))
    print("Dataset:", DATA_YAML)
    print("Output:", RESULTS_DIR / RUN_NAME)
    print("Epochs:", EPOCHS)
    print("Image size:", IMAGE_SIZE)
    print("Batch:", BATCH_SIZE)
    print("Workers:", WORKERS)

    # Load pretrained YOLOv8n
    print("\nLoading YOLOv8n pretrained weights...")
    model = YOLO("yolov8n.pt")

    # Start training
    print("\nStarting training...\n")

    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=WORKERS,
        device=0,

        project=str(RESULTS_DIR),
        name=RUN_NAME,
        exist_ok=False,

        seed=SEED,
        deterministic=True,
        patience=PATIENCE,

        optimizer="auto",
        pretrained=True,
        amp=True,

        cache=False,
        close_mosaic=10,

        save=True,
        save_period=10,
        plots=True,
        verbose=True
    )

    print("\n" + "=" * 60)
    print("TRAINING FINISHED")
    print("Best model:", model.trainer.best)
    print("Last model:", model.trainer.last)
    print("=" * 60)


if __name__ == "__main__":
    main()
