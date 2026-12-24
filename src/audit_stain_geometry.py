
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABEL_ROOT = ROOT / "YOLO" / "labels"

CLASS_ID = 5


def inspect_split(split):

    files = list((LABEL_ROOT / split).glob("*.txt"))

    total = 0
    files_with_stain = set()

    out_of_bounds = []
    suspicious_large = []
    small_boxes = []

    areas = []

    for file in files:

        for line_no, line in enumerate(
            file.read_text(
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

            total += 1
            files_with_stain.add(file.name)

            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2

            area = w * h
            areas.append(area)

            errors = []

            if not (0 <= cx <= 1):
                errors.append("cx outside 0..1")

            if not (0 <= cy <= 1):
                errors.append("cy outside 0..1")

            if not (0 < w <= 1):
                errors.append("invalid width")

            if not (0 < h <= 1):
                errors.append("invalid height")

            if x1 < 0 or x2 > 1:
                errors.append("horizontal boundary exceeded")

            if y1 < 0 or y2 > 1:
                errors.append("vertical boundary exceeded")

            item = {
                "file": file.name,
                "line": line_no,
                "area": area,
                "bbox": (cx, cy, w, h),
            }

            if errors:
                item["errors"] = errors
                out_of_bounds.append(item)

            if area > 0.5:
                suspicious_large.append(item)

            if 0 < area < 0.01:
                small_boxes.append(item)

    print("\n" + "=" * 65)
    print("SPLIT:", split.upper())
    print("=" * 65)

    print("Total stain boxes:", total)
    print("Images containing stain:", len(files_with_stain))
    print("Out-of-bounds boxes:", len(out_of_bounds))
    print("Very large boxes (>50% image):", len(suspicious_large))
    print("Small boxes (<1% image):", len(small_boxes))

    print("\nOUT-OF-BOUNDS EXAMPLES:")

    for item in out_of_bounds[:15]:
        print(item)

    print("\nLARGEST STAIN BOXES:")

    for item in sorted(
        suspicious_large,
        key=lambda x: x["area"],
        reverse=True,
    )[:10]:
        print(item)

    print("\nSMALLEST STAIN BOXES:")

    for item in sorted(
        small_boxes,
        key=lambda x: x["area"],
    )[:5]:
        print(item)


if __name__ == "__main__":

    for split in ["train", "val", "test"]:
        inspect_split(split)
