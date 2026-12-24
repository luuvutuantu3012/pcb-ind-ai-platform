
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "reports" / "stain_audit" / "stain_review_manifest.csv"
OUTPUT = ROOT / "reports" / "stain_audit" / "stain_review_shortlist.csv"

SEED = 42

df = pd.read_csv(SOURCE)

for col in [
    "cx", "cy", "width", "height", "area_percent",
    "x1", "y1", "x2", "y2"
]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Measure actual overflow, instead of treating every tiny
# floating-point rounding error as a serious problem.
df["overflow"] = pd.concat([
    (-df["x1"]).clip(lower=0),
    (-df["y1"]).clip(lower=0),
    (df["x2"] - 1).clip(lower=0),
    (df["y2"] - 1).clip(lower=0),
], axis=1).max(axis=1)

df["significant_overflow"] = df["overflow"] > 0.001
df["large"] = df["area_percent"] > 50
df["small"] = df["area_percent"] < 1

# Group by image: one image may contain several stain boxes.
keys = ["split", "image"]

groups = []

for (split, image), part in df.groupby(keys):

    flags = []

    if part["significant_overflow"].any():
        flags.append("SIGNIFICANT_OVERFLOW")

    if part["large"].any():
        flags.append("LARGE_BOX")

    if part["small"].any():
        flags.append("SMALL_BOX")

    groups.append({
        "split": split,
        "image": image,
        "image_path": part.iloc[0]["image_path"],
        "label_file": part.iloc[0]["label_file"],
        "box_count": len(part),
        "max_overflow": part["overflow"].max(),
        "max_area_percent": part["area_percent"].max(),
        "has_overflow": part["significant_overflow"].any(),
        "has_large": part["large"].any(),
        "has_small": part["small"].any(),
        "reason": "; ".join(flags) if flags else "NORMAL",
    })

images = pd.DataFrame(groups)

# All high-risk images are included.
high = images[
    images["has_overflow"] | images["has_large"]
].copy()

high["priority"] = "HIGH"

# Small-box sample: 12 images, stratified by split.
small_pool = images[
    images["has_small"] & ~images.index.isin(high.index)
]

small_samples = []

for split, amount in [
    ("train", 8),
    ("val", 2),
    ("test", 2),
]:
    pool = small_pool[
        small_pool["split"] == split
    ]

    if not pool.empty:
        small_samples.append(
            pool.sample(
                n=min(amount, len(pool)),
                random_state=SEED,
            )
        )

small = (
    pd.concat(small_samples)
    if small_samples else images.iloc[0:0].copy()
)
small["priority"] = "SAMPLE_SMALL"

# Random normal sample: 12 images, stratified by split.
excluded = set(high.index) | set(small.index)

normal_pool = images[
    ~images.index.isin(excluded)
    & ~images["has_small"]
]

normal_samples = []

for split, amount in [
    ("train", 8),
    ("val", 2),
    ("test", 2),
]:
    pool = normal_pool[
        normal_pool["split"] == split
    ]

    if not pool.empty:
        normal_samples.append(
            pool.sample(
                n=min(amount, len(pool)),
                random_state=SEED,
            )
        )

normal = (
    pd.concat(normal_samples)
    if normal_samples else images.iloc[0:0].copy()
)
normal["priority"] = "SAMPLE_NORMAL"

shortlist = pd.concat(
    [high, small, normal],
    ignore_index=True,
)

shortlist = shortlist.sort_values(
    ["priority", "split", "image"],
)

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

shortlist.to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig",
)

print("ORIGINAL BOXES:", len(df))
print("UNIQUE IMAGES:", len(images))
print("HIGH-RISK IMAGES:", len(high))
print("SMALL-BOX SAMPLES:", len(small))
print("NORMAL SAMPLES:", len(normal))
print("TOTAL REVIEW IMAGES:", len(shortlist))
print("OUTPUT:", OUTPUT)
