
from pathlib import Path
import shutil
import yaml

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "YOLO"
REVIEW = ROOT / "YOLO_STAIN_REVIEW"
TARGET = ROOT / "YOLO_STAIN_V2"

SPLITS = ["train", "val", "test"]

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

# 15 file nhan da duoc review/chinh sua
OVERRIDES = [
    ("test", "5897_b_051.txt"),
    ("test", "5897_b_076.txt"),
    ("test", "6334_t_028.txt"),
    ("test", "6445_b_026.txt"),

    ("train", "5830_b_019.txt"),
    ("train", "5830_b_036.txt"),
    ("train", "6089_b_024.txt"),
    ("train", "6195_b_005.txt"),
    ("train", "6195_b_029.txt"),
    ("train", "6213_b_151.txt"),
    ("train", "6331_b_146.txt"),
    ("train", "6334_b_161.txt"),

    ("val", "6581_b_124.txt"),
    ("val", "6581_b_129.txt"),
    ("val", "6581_b_152.txt"),
]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def get_images(folder):
    return [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]


def validate_label(path):
    errors = []
    lines = path.read_text(encoding="utf-8").splitlines()

    for line_no, line in enumerate(lines, 1):
        parts = line.split()

        if len(parts) != 5:
            errors.append(f"Dong {line_no}: sai so cot")
            continue

        try:
            cls = int(parts[0])
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            errors.append(f"Dong {line_no}: khong phai so hop le")
            continue

        if cls < 0 or cls >= len(CLASS_NAMES):
            errors.append(f"Dong {line_no}: class khong hop le")

        if not all(map(lambda v: 0 <= v <= 1, [x, y, w, h])):
            errors.append(f"Dong {line_no}: gia tri ngoai [0,1]")

        if w <= 0 or h <= 0:
            errors.append(f"Dong {line_no}: box rong")

        if x - w / 2 < -1e-6 or x + w / 2 > 1 + 1e-6:
            errors.append(f"Dong {line_no}: box vuot chieu ngang")

        if y - h / 2 < -1e-6 or y + h / 2 > 1 + 1e-6:
            errors.append(f"Dong {line_no}: box vuot chieu doc")

    return errors


def main():
    print("PCB-IND - BUILD YOLO_STAIN_V2")
    print("=" * 55)

    if not SOURCE.exists():
        raise FileNotFoundError("Khong tim thay YOLO goc")

    if not REVIEW.exists():
        raise FileNotFoundError("Khong tim thay YOLO_STAIN_REVIEW")

    if TARGET.exists():
        raise FileExistsError(
            "YOLO_STAIN_V2 da ton tai. Khong ghi de du lieu."
        )

    # Kiem tra dataset goc
    print("\n1. KIEM TRA DATASET GOC")

    for split in SPLITS:
        images = get_images(SOURCE / "images" / split)
        labels = list(
            (SOURCE / "labels" / split).glob("*.txt")
        )

        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}

        print(
            f"{split}: {len(images)} images | "
            f"{len(labels)} labels"
        )

        if image_stems != label_stems:
            missing_labels = image_stems - label_stems
            missing_images = label_stems - image_stems

            raise RuntimeError(
                f"Khong khop {split}: "
                f"thieu nhan={len(missing_labels)}, "
                f"thieu anh={len(missing_images)}"
            )

    # Kiem tra 15 nhan thay the
    print("\n2. KIEM TRA 15 NHAN MOI")

    for split, filename in OVERRIDES:
        path = REVIEW / "labels" / split / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Thieu nhan moi: {path}"
            )

        errors = validate_label(path)

        if errors:
            raise RuntimeError(
                f"Nhãn moi khong hop le: {filename}\n"
                + "\n".join(errors)
            )

        print("OK:", split, filename)

    # Sao chep dataset
    print("\n3. SAO CHEP DATASET")

    shutil.copytree(
        SOURCE / "images",
        TARGET / "images"
    )

    shutil.copytree(
        SOURCE / "labels",
        TARGET / "labels"
    )

    # Thay 15 nhan da review
    print("\n4. THAY NHAN DA CHINH SUA")

    for split, filename in OVERRIDES:
        src = REVIEW / "labels" / split / filename
        dst = TARGET / "labels" / split / filename

        shutil.copy2(src, dst)
        print("UPDATED:", split, filename)

    # Tao data.yaml
    data = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": CLASS_NAMES,
    }

    with open(TARGET / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(
            data,
            f,
            allow_unicode=True,
            sort_keys=False
        )

    # Thong ke va kiem tra nhan sau khi tao
    print("\n5. KIEM TRA YOLO_STAIN_V2")

    total_images = 0
    total_labels = 0
    total_bad_lines = 0

    for split in SPLITS:
        images = get_images(TARGET / "images" / split)
        labels = list(
            (TARGET / "labels" / split).glob("*.txt")
        )

        total_images += len(images)
        total_labels += len(labels)

        bad = 0
        for label in labels:
            bad += len(validate_label(label))

        total_bad_lines += bad

        print(
            f"{split}: {len(images)} images | "
            f"{len(labels)} labels | "
            f"{bad} dong can kiem tra"
        )

    print("\n" + "=" * 55)
    print("HOAN TAT TAO YOLO_STAIN_V2")
    print("Tong anh:", total_images)
    print("Tong nhan:", total_labels)
    print("So file thay the:", len(OVERRIDES))
    print("So dong nhan can kiem tra:", total_bad_lines)
    print("Data YAML:", TARGET / "data.yaml")
    print("=" * 55)

    if total_images != 4789 or total_labels != 4789:
        print("CANH BAO: So luong dataset khac du kien!")

    if total_bad_lines:
        print(
            "CAN KIEM TRA CAC NHAN LOI TRUOC KHI HUAN LUYEN."
        )
    else:
        print("KIEM TRA DINH DANG VA TOA DO: PASSED")


if __name__ == "__main__":
    main()
