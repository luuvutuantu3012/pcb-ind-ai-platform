
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABEL_ROOT = ROOT / "YOLO_STAIN_REVIEW" / "labels"

files = list(LABEL_ROOT.glob("*/*.txt"))

print("SO FILE NHAN MOI:", len(files))
print("=" * 60)

errors = 0
total_boxes = 0

for path in sorted(files):
    lines = path.read_text(encoding="utf-8").splitlines()
    file_errors = 0

    for number, line in enumerate(lines, 1):
        parts = line.split()

        if len(parts) != 5:
            print("SAI SO COT:", path.name, "dong", number)
            errors += 1
            file_errors += 1
            continue

        try:
            cls = int(parts[0])
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            print("SAI DINH DANG:", path.name, "dong", number)
            errors += 1
            file_errors += 1
            continue

        if not (0 <= cls <= 7 and
                0 <= x <= 1 and 0 <= y <= 1 and
                0 < w <= 1 and 0 < h <= 1 and
                x - w/2 >= -1e-6 and
                y - h/2 >= -1e-6 and
                x + w/2 <= 1.000001 and
                y + h/2 <= 1.000001):
            print("TOA DO KHONG HOP LE:",
                  path.name, "dong", number)
            errors += 1
            file_errors += 1

    total_boxes += len(lines)

    if file_errors == 0:
        print("OK:", path.parent.name, path.name,
              "|", len(lines), "boxes")

print("=" * 60)
print("TONG SO FILE:", len(files))
print("TONG SO BOX:", total_boxes)
print("SO LOI:", errors)

if errors == 0:
    print("VALIDATION PASSED")
else:
    print("CAN KIEM TRA LAI")
