
import pandas as pd
from pathlib import Path
from PIL import Image

root = Path(".")
audit = root / "reports" / "stain_audit"

df = pd.read_csv(
    audit / "stain_correction_candidates.csv",
    keep_default_na=False
)

df = df[df["audit_result"].isin([
    "NEEDS_CORRECTION",
    "NEEDS_FOLLOWUP"
])]

output = audit / "stain_20_detailed_report.txt"

with open(output, "w", encoding="utf-8") as f:
    f.write("PCB-IND - STAIN REVIEW: 20 IMAGES\n")
    f.write("=" * 75 + "\n")

    for i, row in enumerate(df.itertuples(index=False), 1):
        image_path = Path(row.image_path)
        label_path = Path(row.label_file_decision)

        f.write(f"\n\nIMAGE {i}/20\n")
        f.write("-" * 65 + "\n")
        f.write(f"Split: {row.split}\n")
        f.write(f"Image: {row.image}\n")
        f.write(f"Result: {row.audit_result}\n")
        f.write(f"Verdict: {row.verdict}\n")
        f.write(f"Notes: {row.notes}\n")
        f.write(f"Selected label lines: {row.box_lines}\n")

        if not image_path.exists() or not label_path.exists():
            f.write("ERROR: Missing image or label file\n")
            continue

        with Image.open(image_path) as im:
            width, height = im.size

        f.write(f"Image size: {width} x {height}\n")
        f.write(f"Label file: {label_path}\n")

        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

        selected = {
            int(x.strip())
            for x in str(row.box_lines).split(",")
            if x.strip().isdigit()
        }

        for line_no, line in enumerate(lines, 1):
            parts = line.split()

            if len(parts) != 5:
                f.write(f"Line {line_no}: INVALID: {line}\n")
                continue

            cls, xc, yc, bw, bh = map(float, parts)

            x1 = (xc - bw / 2) * width
            y1 = (yc - bh / 2) * height
            x2 = (xc + bw / 2) * width
            y2 = (yc + bh / 2) * height

            area = bw * bh * 100
            marker = "REVIEWED BOX" if line_no in selected else "OTHER BOX"

            f.write(
                f"Line {line_no} [{marker}]: "
                f"class={int(cls)}, "
                f"xywh=({xc:.6f}, {yc:.6f}, {bw:.6f}, {bh:.6f}), "
                f"pixel_xyxy=({x1:.1f}, {y1:.1f}, "
                f"{x2:.1f}, {y2:.1f}), "
                f"area={area:.2f}%\n"
            )

print("Report created:", output.resolve())
print("Images:", len(df))
