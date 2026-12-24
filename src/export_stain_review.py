
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]

LABEL_ROOT = ROOT / "YOLO" / "labels"
IMAGE_ROOT = ROOT / "YOLO" / "images"
OUTPUT = ROOT / "reports" / "stain_audit" / "stain_review_manifest.csv"

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]


def get_image_map(split):
    folder = IMAGE_ROOT / split
    return {
        p.stem.lower(): str(p)
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }


def main():

    rows = []

    for split in ["train", "val", "test"]:

        label_dir = LABEL_ROOT / split
        image_map = get_image_map(split)

        for label_file in label_dir.glob("*.txt"):

            for line_no, line in enumerate(
                label_file.read_text(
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

                if cls != 5:
                    continue

                x1 = cx - w / 2
                y1 = cy - h / 2
                x2 = cx + w / 2
                y2 = cy + h / 2

                area_pct = w * h * 100

                outside = (
                    x1 < 0 or y1 < 0
                    or x2 > 1 or y2 > 1
                    or w <= 0 or h <= 0
                )

                large = area_pct > 50
                small = 0 < area_pct < 1

                flags = []

                if outside:
                    flags.append("OUT_OF_BOUNDS")

                if large:
                    flags.append("LARGE_BOX")

                if small:
                    flags.append("SMALL_BOX")

                if not flags:
                    flags.append("NORMAL")

                rows.append({
                    "split": split,
                    "image": label_file.stem,
                    "image_path": image_map.get(
                        label_file.stem.lower(), ""
                    ),
                    "label_file": str(
                        label_file.relative_to(ROOT)
                    ),
                    "line": line_no,
                    "cx": cx,
                    "cy": cy,
                    "width": w,
                    "height": h,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "area_percent": round(area_pct, 4),
                    "out_of_bounds": outside,
                    "large_box": large,
                    "small_box": small,
                    "review_status": "; ".join(flags),
                })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fields = list(rows[0].keys()) if rows else []

    with OUTPUT.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("TOTAL STAIN BOXES:", len(rows))
    print("OUT OF BOUNDS:", sum(r["out_of_bounds"] for r in rows))
    print("LARGE BOXES:", sum(r["large_box"] for r in rows))
    print("SMALL BOXES:", sum(r["small_box"] for r in rows))
    print("MISSING IMAGES:", sum(not r["image_path"] for r in rows))
    print("CSV CREATED:", OUTPUT)


if __name__ == "__main__":
    main()

