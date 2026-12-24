
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

ROOT = Path(__file__).resolve().parents[1]

IMAGE_ROOT = ROOT / "YOLO" / "images"
LABEL_ROOT = ROOT / "YOLO" / "labels"
OUTPUT_ROOT = ROOT / "reports" / "stain_audit"

CLASS_ID = 5
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CELL_W = 360
CELL_H = 285
COLS = 3
ROWS = 4
PER_PAGE = COLS * ROWS


def get_image_map(folder):

    result = {}

    for path in folder.rglob("*"):

        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            result[path.stem.lower()] = path

    return result


def read_stain_boxes(label_path):

    boxes = []

    for line_no, line in enumerate(
        label_path.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines(),
        start=1,
    ):

        parts = line.split()

        if len(parts) != 5:
            continue

        try:
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
        except ValueError:
            continue

        if cls != CLASS_ID:
            continue

        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2

        overflow = max(
            0,
            -x1,
            -y1,
            x2 - 1,
            y2 - 1,
        )

        area = w * h

        boxes.append({
            "line": line_no,
            "bbox": (x1, y1, x2, y2),
            "area": area,
            "overflow": overflow,
        })

    return boxes


def render_sample(image_path, boxes, filename, reasons):

    image = Image.open(image_path).convert("RGB")

    original_w, original_h = image.size

    draw = ImageDraw.Draw(image)

    for box in boxes:

        x1, y1, x2, y2 = box["bbox"]

        coords = (
            int(x1 * original_w),
            int(y1 * original_h),
            int(x2 * original_w),
            int(y2 * original_h),
        )

        draw.rectangle(
            coords,
            outline="red",
            width=max(2, original_w // 150),
        )

    image.thumbnail((CELL_W - 12, CELL_H - 48))

    canvas = Image.new(
        "RGB",
        (CELL_W, CELL_H),
        "#202630",
    )

    offset_x = (CELL_W - image.width) // 2
    offset_y = 5

    canvas.paste(image, (offset_x, offset_y))

    draw = ImageDraw.Draw(canvas)

    draw.text(
        (7, CELL_H - 38),
        filename[:42],
        fill="white",
    )

    draw.text(
        (7, CELL_H - 20),
        reasons[:48],
        fill="#ff7777",
    )

    return canvas


def main():

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for split in ["train", "val", "test"]:

        image_dir = IMAGE_ROOT / split
        label_dir = LABEL_ROOT / split

        image_map = get_image_map(image_dir)

        candidates = []
        small_candidates = []

        for label_path in label_dir.glob("*.txt"):

            boxes = read_stain_boxes(label_path)

            if not boxes:
                continue

            outside = [
                b for b in boxes
                if b["overflow"] > 0.0001
            ]

            large = [
                b for b in boxes
                if b["area"] > 0.5
            ]

            small = [
                b for b in boxes
                if 0 < b["area"] < 0.01
            ]

            reasons = []

            if outside:
                reasons.append("OUT OF BOUNDS")

            if large:
                reasons.append("LARGE BOX")

            if reasons:

                candidates.append({
                    "path": label_path,
                    "boxes": boxes,
                    "reason": " + ".join(reasons),
                })

            if small:

                smallest = min(
                    small,
                    key=lambda b: b["area"],
                )

                small_candidates.append({
                    "path": label_path,
                    "boxes": boxes,
                    "reason": "SMALL BOX",
                    "area": smallest["area"],
                })

        # Add up to eight smallest examples for review.
        candidates.extend(
            sorted(
                small_candidates,
                key=lambda x: x["area"],
            )[:8]
        )

        samples = []

        missing_images = 0

        for item in candidates:

            filename = item["path"].stem.lower()
            image_path = image_map.get(filename)

            if image_path is None:
                missing_images += 1
                continue

            try:

                sample = render_sample(
                    image_path,
                    item["boxes"],
                    item["path"].name,
                    item["reason"],
                )

                samples.append(sample)

            except Exception as error:
                print("IMAGE ERROR:", filename, error)

        pages = math.ceil(len(samples) / PER_PAGE)

        for page_index in range(pages):

            page_samples = samples[
                page_index * PER_PAGE:
                (page_index + 1) * PER_PAGE
            ]

            sheet = Image.new(
                "RGB",
                (COLS * CELL_W, ROWS * CELL_H),
                "#0b0d12",
            )

            for index, sample in enumerate(page_samples):

                x = (index % COLS) * CELL_W
                y = (index // COLS) * CELL_H

                sheet.paste(sample, (x, y))

            output_path = OUTPUT_ROOT / (
                f"stain_{split}_page_{page_index + 1}.jpg"
            )

            sheet.save(
                output_path,
                quality=92,
            )

            print("CREATED:", output_path)

        print("\n", split.upper())
        print("Suspicious candidates:", len(candidates))
        print("Rendered images:", len(samples))
        print("Missing images:", missing_images)

    print("\nAUDIT VISUALIZATION COMPLETE.")
    print("OUTPUT:", OUTPUT_ROOT)


if __name__ == "__main__":
    main()
