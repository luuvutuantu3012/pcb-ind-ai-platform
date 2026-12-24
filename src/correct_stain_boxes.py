
from pathlib import Path
import cv2
import pandas as pd
import numpy as np
import shutil

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "reports" / "stain_audit" / "stain_correction_candidates.csv"
OUT = ROOT / "YOLO_STAIN_REVIEW" / "labels"

df = pd.read_csv(CSV)
df = df[df["audit_result"] == "NEEDS_CORRECTION"].copy()

if df.empty:
    raise SystemExit("Khong tim thay anh NEEDS_CORRECTION.")

def parse_lines(value):
    if pd.isna(value):
        return []
    return [int(x.strip()) for x in str(value).split(",") if x.strip()]

def draw_image(image, boxes, current, total, image_name):
    display = image.copy()

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(display, f"New STAIN {i+1}",
                    (x1, max(18, y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 0), 1)

    cv2.putText(display, f"{image_name} | Draw box {current}/{total}",
                (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (0, 0, 255), 1)

    cv2.putText(display, "Drag mouse to draw | ENTER confirm | BACKSPACE undo",
                (5, 42), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (255, 255, 0), 1)

    return display

for index, row in df.iterrows():
    existing_output = OUT / str(row["split"]) / (
        Path(row["label_file_decision"]).name
    )

    if existing_output.exists():
        print("DA CO NHAN MOI, BO QUA:", row["image"])
        continue
    split = str(row["split"])
    name = str(row["image"])
    image_path = Path(row["image_path"])
    label_path = Path(row["label_file_decision"])

    if not image_path.is_absolute():
        image_path = ROOT / image_path
    if not label_path.is_absolute():
        label_path = ROOT / label_path

    if not image_path.exists() or not label_path.exists():
        print("THIEU FILE:", name)
        continue

    selected = parse_lines(row.get("box_lines", ""))
    if not selected:
        print("KHONG CO BOX DUOC CHON:", name)
        continue

    image_data = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)

    if image is None:
        print("KHONG DOC DUOC ANH:", name)
        continue

    height, width = image.shape[:2]
    original_lines = label_path.read_text(encoding="utf-8").splitlines()

    height, width = image.shape[:2]
    original_lines = label_path.read_text(encoding="utf-8").splitlines()

    print("\nDang xu ly:", name)
    print("So box can ve lai:", len(selected))

    output_lines = []
    for line_no, line in enumerate(original_lines, start=1):
        if line_no not in selected and line.strip():
            output_lines.append(line)

    new_boxes = []
    drawing = False
    start = None
    temp_box = None
    window = "PCB-IND STAIN BOX EDITOR"

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    def mouse(event, x, y, flags, param):
        nonlocal_dummy = None
        global drawing, start, temp_box

        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            start = (x, y)
            temp_box = None

        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            temp_box = (start[0], start[1], x, y)

        elif event == cv2.EVENT_LBUTTONUP and drawing:
            drawing = False
            temp_box = (start[0], start[1], x, y)

    cv2.setMouseCallback(window, mouse)

    confirmed = False
    while True:
        current_image = image.copy()

        for i, box in enumerate(new_boxes):
            x1, y1, x2, y2 = box
            cv2.rectangle(current_image, (x1, y1), (x2, y2),
                          (0, 255, 0), 2)

        if temp_box:
            x1, y1, x2, y2 = temp_box
            cv2.rectangle(current_image, (x1, y1), (x2, y2),
                          (0, 255, 255), 2)

        cv2.putText(current_image,
                    f"{name} | {len(new_boxes)+1}/{len(selected)}",
                    (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 255), 1)
        cv2.putText(current_image,
                    "Drag=draw | ENTER=confirm | BACKSPACE=undo | N=skip | Q=quit",
                    (5, 43), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (255, 255, 0), 1)

        cv2.imshow(window, current_image)
        key = cv2.waitKey(20) & 0xFF

        if key in (13, 10):
            if temp_box and len(new_boxes) < len(selected):
                x1, y1, x2, y2 = temp_box
                x1, x2 = sorted((max(0, min(width-1, x1)),
                                 max(0, min(width-1, x2))))
                y1, y2 = sorted((max(0, min(height-1, y1)),
                                 max(0, min(height-1, y2))))

                if x2 > x1 and y2 > y1:
                    new_boxes.append((x1, y1, x2, y2))
                    temp_box = None

            if len(new_boxes) == len(selected):
                confirmed = True
                break

        elif key in (8, 127):
            if new_boxes:
                new_boxes.pop()

        elif key == ord("n"):
            print("BO QUA:", name)
            break

        elif key == ord("q"):
            cv2.destroyAllWindows()
            raise SystemExit("Da dung chuong trinh. Nhan da luu van duoc giu.")

    cv2.destroyAllWindows()

    if not confirmed:
        continue

    for x1, y1, x2, y2 in new_boxes:
        xc = ((x1 + x2) / 2) / width
        yc = ((y1 + y2) / 2) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        output_lines.append(
            f"5 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
        )

    out_dir = OUT / split
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / label_path.name

    out_file.write_text(
        "\n".join(output_lines) + "\n",
        encoding="utf-8"
    )

    print("DA LUU NHAN MOI:", out_file)

print("\nHOAN TAT LUOT XU LY.")
print("Nhan goc trong YOLO van duoc giu nguyen.")
