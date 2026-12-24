
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from ultralytics import YOLO


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_WEIGHTS = (
    PROJECT_ROOT
    / "results"
    / "yolo26"
    / "pcb_yolo26n_100e"
    / "weights"
    / "best.pt"
)

DEFAULT_CLASSES = PROJECT_ROOT / "classes.json"


# ============================================================
# PCB DETECTOR
# ============================================================

class PCBDetector:
    """PCB defect detection using the trained YOLO26n model."""

    def __init__(
        self,
        weights: str | Path = DEFAULT_WEIGHTS,
        classes_file: str | Path = DEFAULT_CLASSES,
        device: str | None = None,
    ) -> None:

        self.weights = Path(weights)
        self.classes_file = Path(classes_file)
        self.device = device

        if not self.weights.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy trọng số YOLO: {self.weights}"
            )

        if not self.classes_file.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy file classes.json: {self.classes_file}"
            )

        with self.classes_file.open("r", encoding="utf-8") as file:
            class_data = json.load(file)

        classes = class_data.get("classes", [])

        if not classes:
            raise ValueError("classes.json không chứa danh sách lớp.")

        self.class_names = {
            int(item["id"]): str(item["name"])
            for item in classes
        }

        self.model = YOLO(str(self.weights))

        print("YOLO26n loaded successfully.")
        print(f"Number of classes: {len(self.class_names)}")
        print(f"Device: {self.device or 'Auto'}")

    @staticmethod
    def _load_image(image: str | Path | Image.Image) -> Image.Image:

        if isinstance(image, Image.Image):
            return image.convert("RGB")

        image_path = Path(image)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy ảnh: {image_path}"
            )

        with Image.open(image_path) as img:
            return img.convert("RGB")

    def predict(
        self,
        image: str | Path | Image.Image,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
    ) -> dict[str, Any]:
        """
        Detect PCB defects.

        Returns:
            {
                "annotated_image": PIL.Image,
                "detections": list,
                "summary": dict
            }
        """

        if not 0.0 <= conf <= 1.0:
            raise ValueError("conf phải nằm trong khoảng 0 đến 1.")

        if not 0.0 <= iou <= 1.0:
            raise ValueError("iou phải nằm trong khoảng 0 đến 1.")

        if imgsz <= 0:
            raise ValueError("imgsz phải lớn hơn 0.")

        original_image = self._load_image(image)

        predict_args = {
            "conf": conf,
            "iou": iou,
            "imgsz": imgsz,
            "verbose": False,
        }

        if self.device is not None:
            predict_args["device"] = self.device

        results = self.model.predict(
            source=original_image,
            **predict_args,
        )

        if not results:
            raise RuntimeError("YOLO không trả về kết quả.")

        result = results[0]
        detections = []

        if result.boxes is not None:
            for box in result.boxes:

                class_id = int(box.cls.item())
                confidence = float(box.conf.item())

                coordinates = [
                    round(float(value), 2)
                    for value in box.xyxy[0].tolist()
                ]

                class_name = self.class_names.get(
                    class_id,
                    f"class_{class_id}",
                )

                detections.append({
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence, 4),
                    "bbox": coordinates,
                })

        # YOLO plot returns a BGR NumPy image.
        annotated_bgr = result.plot()

        annotated_rgb = np.ascontiguousarray(
            annotated_bgr[:, :, ::-1]
        )

        annotated_image = Image.fromarray(annotated_rgb)

        counts = {
            name: 0
            for name in self.class_names.values()
        }

        for detection in detections:
            name = detection["class_name"]
            counts[name] = counts.get(name, 0) + 1

        summary = {
            "total_detections": len(detections),
            "image_width": original_image.width,
            "image_height": original_image.height,
            "counts": counts,
        }

        return {
            "annotated_image": annotated_image,
            "detections": detections,
            "summary": summary,
        }
