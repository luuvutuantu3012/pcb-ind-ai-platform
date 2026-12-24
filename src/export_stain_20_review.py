
import pandas as pd
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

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

out = audit / "visual_review"
out.mkdir(parents=True, exist_ok=True)

cell_w, cell_h = 520, 410
cols = 2
rows = math.ceil(len(df) / cols)

sheet = Image.new(
    "RGB",
    (cols * cell_w, rows * cell_h),
    "white"
)

canvas = ImageDraw.Draw(sheet)
font = ImageFont.load_default()

for i, row in enumerate(df.itertuples(index=False)):
    image_path = Path(row.image_path)
    label_path = root / row.label_file_decision

    im = Image.open(image_path).convert("RGB")
    original_w, original_h = im.size

    im.thumbnail((500, 350))
    sx = im.width / original_w
    sy = im.height / original_h

    draw = ImageDraw.Draw(im)

    selected = {
        int(v.strip())
        for v in str(row.box_lines).split(",")
        if v.strip().isdigit()
    }

    lines = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    for line_no, line in enumerate(lines, start=1):
        parts = line.split()

        if len(parts) != 5:
            continue

        cls, xc, yc, bw, bh = map(float, parts)

        if int(cls) != 5:
            continue

        x1 = (xc - bw / 2) * original_w * sx
        y1 = (yc - bh / 2) * original_h * sy
        x2 = (xc + bw / 2) * original_w * sx
        y2 = (yc + bh / 2) * original_h * sy

        color = "red" if line_no in selected else "yellow"

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=3
        )

    x = (i % cols) * cell_w
    y = (i // cols) * cell_h

    sheet.paste(im, (x + 10, y + 35))

    label = (
        f"{i + 1}. {row.split} | {row.image} | "
        f"{row.audit_result} | lines: {row.box_lines}"
    )

    canvas.text(
        (x + 10, y + 8),
        label,
        fill="black",
        font=font
    )

jpg = out / "stain_20_review.jpg"
sheet.save(jpg, quality=92)

df[[
    "split",
    "image",
    "audit_result",
    "verdict",
    "box_lines",
    "notes"
]].to_csv(
    out / "stain_20_review_index.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Images:", len(df))
print("Saved:", jpg.resolve())
print("Index:", (out / "stain_20_review_index.csv").resolve())
