
from pathlib import Path
from collections import Counter
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
LABEL_ROOT = ROOT / "YOLO" / "labels"

CLASS_NAMES = [
    "mouse_bite",
    "missing_copper",
    "scratch",
    "spurious_copper",
    "copper_burr",
    "stain",
    "short",
    "open",
]


def read_split(split):

    files = list((LABEL_ROOT / split).glob("*.txt"))

    counts = Counter()
    stain_boxes = []
    invalid = 0

    for file in files:

        for line in file.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines():

            parts = line.split()

            if not parts:
                continue

            try:
                if len(parts) != 5:
                    invalid += 1
                    continue

                cls = int(parts[0])
                cx, cy, w, h = map(float, parts[1:])

                if cls < 0 or cls >= len(CLASS_NAMES):
                    invalid += 1
                    continue

                counts[cls] += 1

                if cls == 5:
                    stain_boxes.append({
                        "width": w,
                        "height": h,
                        "area": w * h,
                        "cx": cx,
                        "cy": cy,
                    })

            except (ValueError, IndexError):
                invalid += 1

    return files, counts, stain_boxes, invalid


for split in ["train", "val", "test"]:

    files, counts, stains, invalid = read_split(split)

    print("\n" + "=" * 55)
    print("DATASET:", split.upper())
    print("LABEL FILES:", len(files))
    print("INVALID LINES:", invalid)

    print("\nCLASS DISTRIBUTION:")

    for class_id, name in enumerate(CLASS_NAMES):
        print(
            f"{class_id}: {name:20s} "
            f"{counts[class_id]:5d}"
        )

    print("\nSTAIN BOX DIMENSIONS:")

    if stains:

        widths = [x["width"] for x in stains]
        heights = [x["height"] for x in stains]
        areas = [x["area"] for x in stains]

        print("Count:", len(stains))
        print("Median width:", round(median(widths), 5))
        print("Median height:", round(median(heights), 5))
        print("Median area:", round(median(areas), 6))

        tiny = sum(x < 0.01 for x in areas)

        print(
            "Boxes area below 1% image:",
            tiny,
            f"({tiny / len(areas) * 100:.2f}%)",
        )

        print(
            "Smallest area:",
            round(min(areas), 7),
        )

        print(
            "Largest area:",
            round(max(areas), 6),
        )

    else:
        print("No stain annotations found.")
