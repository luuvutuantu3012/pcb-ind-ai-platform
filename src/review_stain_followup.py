
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import csv

ROOT = Path(__file__).resolve().parents[1]

CANDIDATES = ROOT / "reports" / "stain_audit" / "stain_correction_candidates.csv"
OUTPUT = ROOT / "reports" / "stain_audit" / "stain_followup_decisions.csv"

FOLLOWUP_NAMES = {
    "6340_b_010", "6374_b_012", "6404_b_003",
    "5809_t_039", "5830_b_019", "6541_b_010",
    "6445_b_026", "5897_b_076"
}

def resolve_path(value):
    p = Path(str(value))
    if p.is_absolute() and p.exists():
        return p
    p = ROOT / p
    if p.exists():
        return p
    return None

df = pd.read_csv(CANDIDATES)
df = df[df["audit_result"] == "NEEDS_FOLLOWUP"].copy()

done = set()
if OUTPUT.exists():
    old = pd.read_csv(OUTPUT)
    if "image" in old.columns:
        done = set(old["image"].astype(str))

records = []

for _, row in df.iterrows():
    name = str(row["image"])

    if name not in FOLLOWUP_NAMES:
        continue

    if name in done:
        print("DA REVIEW, BO QUA:", name)
        continue

    split = str(row["split"])
    image_path = resolve_path(row.get("image_path", ""))

    if image_path is None:
        for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
            p = ROOT / "YOLO" / "images" / split / (name + ext)
            if p.exists():
                image_path = p
                break

    label_path = resolve_path(row.get("label_file_decision", ""))

    if label_path is None:
        label_path = ROOT / "YOLO" / "labels" / split / (name + ".txt")

    if image_path is None or not image_path.exists():
        print("KHONG TIM THAY ANH:", name)
        continue

    if not label_path.exists():
        print("KHONG TIM THAY NHAN:", name)
        continue

    raw = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)

    if image is None:
        print("LOI DOC ANH:", name)
        continue

    h, w = image.shape[:2]
    display = image.copy()
    stain_count = 0

    lines = label_path.read_text(encoding="utf-8").splitlines()

    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue

        try:
            cls = int(float(parts[0]))
            if cls != 5:
                continue

            x, y, bw, bh = map(float, parts[1:])
            x1 = int((x - bw / 2) * w)
            y1 = int((y - bh / 2) * h)
            x2 = int((x + bw / 2) * w)
            y2 = int((y + bh / 2) * h)

            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            stain_count += 1
        except ValueError:
            continue

    cv2.putText(
        display, f"{name} | STAIN boxes: {stain_count}",
        (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (0, 0, 255), 2
    )

    print("\n========================================")
    print("ANH:", name, "| SPLIT:", split)
    print("SO BOX STAIN:", stain_count)
    print("K = GIU NGUYEN")
    print("C = CAN CHINH SUA")
    print("U = CHUA CHAC CHAN")
    print("S = BO QUA")
    print("========================================")

    cv2.namedWindow("STAIN FOLLOWUP", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("STAIN FOLLOWUP", 1000, 850)
    cv2.imshow("STAIN FOLLOWUP", display)

    while True:
        key = cv2.waitKey(0) & 0xFF

        if key in (ord("k"), ord("c"), ord("u"), ord("s")):
            verdict = {
                ord("k"): "CONFIRMED_OK",
                ord("c"): "NEEDS_CORRECTION",
                ord("u"): "NEEDS_FOLLOWUP",
                ord("s"): "SKIPPED"
            }[key]
            break

    cv2.destroyAllWindows()

    if verdict == "SKIPPED":
        print("DA BO QUA:", name)
        continue

    record = {
        "image": name,
        "split": split,
        "verdict": verdict,
        "stain_boxes": stain_count
    }

    records.append(record)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    write_header = not OUTPUT.exists()

    with open(OUTPUT, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=record.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(record)

    print("DA LUU:", name, verdict)

cv2.destroyAllWindows()

print("\nHOAN TAT LUOT REVIEW.")
print("Ket qua:", OUTPUT)
