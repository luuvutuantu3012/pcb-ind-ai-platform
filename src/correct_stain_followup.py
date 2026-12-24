
from pathlib import Path
import cv2
import numpy as np
import copy

ROOT = Path(__file__).resolve().parents[1]

TASKS = [
    ("test", "6445_b_026"),
    ("test", "5897_b_076"),
    ("train", "5830_b_019"),
]

IMAGE_DIR = ROOT / "YOLO" / "images"
LABEL_DIR = ROOT / "YOLO" / "labels"
OUTPUT_DIR = ROOT / "YOLO_STAIN_REVIEW" / "labels"

# Trang thai giao dien
image_original = None
boxes = []
original_boxes = []
history = []
selected = -1

mode = "edit"
drawing = False
start_point = None
temp_box = None
drag_action = None
drag_original = None
drag_anchor = None

scale = 1.0
window_name = "PCB STAIN FULL EDITOR"


def save_history():
    history.append(copy.deepcopy(boxes))
    if len(history) > 30:
        history.pop(0)


def clamp_box(box):
    h, w = image_original.shape[:2]
    x1, y1, x2, y2 = box

    x1 = max(0, min(int(x1), w - 1))
    x2 = max(0, min(int(x2), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    y2 = max(0, min(int(y2), h - 1))

    return [
        min(x1, x2), min(y1, y2),
        max(x1, x2), max(y1, y2)
    ]


def point_in_box(x, y, box):
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2


def find_box(x, y):
    for i in range(len(boxes) - 1, -1, -1):
        if point_in_box(x, y, boxes[i]):
            return i
    return -1


def find_corner(x, y, box):
    x1, y1, x2, y2 = box
    threshold = max(8, int(12 / scale))

    corners = [
        (x1, y1, "tl"),
        (x2, y1, "tr"),
        (x1, y2, "bl"),
        (x2, y2, "br"),
    ]

    for cx, cy, name in corners:
        if abs(x - cx) <= threshold and abs(y - cy) <= threshold:
            return name

    return None


def mouse_callback(event, x, y, flags, param):
    global drawing, start_point, temp_box
    global selected, drag_action, drag_original, drag_anchor

    ox = int(x / scale)
    oy = int(y / scale)

    h, w = image_original.shape[:2]
    ox = max(0, min(ox, w - 1))
    oy = max(0, min(oy, h - 1))

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_point = (ox, oy)
        temp_box = None
        drag_action = None

        if mode == "add":
            drag_action = "add"
            return

        idx = find_box(ox, oy)

        if idx >= 0:
            selected = idx
            drag_original = boxes[idx].copy()

            corner = find_corner(ox, oy, boxes[idx])

            if corner:
                drag_action = "resize"
                drag_anchor = corner
            else:
                drag_action = "move"

        else:
            selected = -1

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        if drag_action == "add":
            temp_box = clamp_box([
                start_point[0], start_point[1], ox, oy
            ])

        elif drag_action == "move" and selected >= 0:
            dx = ox - start_point[0]
            dy = oy - start_point[1]

            b = drag_original
            temp_box = clamp_box([
                b[0] + dx, b[1] + dy,
                b[2] + dx, b[3] + dy
            ])

        elif drag_action == "resize" and selected >= 0:
            b = drag_original

            if drag_anchor == "tl":
                temp_box = clamp_box([ox, oy, b[2], b[3]])
            elif drag_anchor == "tr":
                temp_box = clamp_box([b[0], oy, ox, b[3]])
            elif drag_anchor == "bl":
                temp_box = clamp_box([ox, b[1], b[2], oy])
            elif drag_anchor == "br":
                temp_box = clamp_box([b[0], b[1], ox, oy])

    elif event == cv2.EVENT_LBUTTONUP and drawing:
        drawing = False

        if temp_box is not None:
            x1, y1, x2, y2 = temp_box

            if x2 - x1 >= 3 and y2 - y1 >= 3:
                if drag_action == "add":
                    save_history()
                    boxes.append(temp_box.copy())
                    selected = len(boxes) - 1

                elif drag_action in ("move", "resize"):
                    if selected >= 0:
                        save_history()
                        boxes[selected] = temp_box.copy()

        temp_box = None
        drag_action = None


def render():
    img = image_original.copy()

    for i, b in enumerate(boxes):
        color = (0, 255, 255) if i == selected else (0, 200, 0)
        x1, y1, x2, y2 = b

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        if i == selected:
            for px, py in [
                (x1, y1), (x2, y1), (x1, y2), (x2, y2)
            ]:
                cv2.circle(img, (px, py), 4, (0, 255, 255), -1)

        cv2.putText(
            img, f"STAIN {i + 1}",
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4, color, 1
        )

    if temp_box is not None:
        x1, y1, x2, y2 = temp_box
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)

    h, w = img.shape[:2]
    img = cv2.resize(
        img, (int(w * scale), int(h * scale))
    )

    return img


def read_boxes(label_path):
    result = []
    other_lines = []

    h, w = image_original.shape[:2]

    lines = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    for line in lines:
        parts = line.split()

        try:
            cls = int(float(parts[0]))

            if cls == 5 and len(parts) == 5:
                xc, yc, bw, bh = map(float, parts[1:])

                x1 = int((xc - bw / 2) * w)
                y1 = int((yc - bh / 2) * h)
                x2 = int((xc + bw / 2) * w)
                y2 = int((yc + bh / 2) * h)

                result.append(
                    clamp_box([x1, y1, x2, y2])
                )
            else:
                other_lines.append(line)

        except (ValueError, IndexError):
            other_lines.append(line)

    return result, other_lines


def save_labels(output_path, other_lines):
    h, w = image_original.shape[:2]

    output_lines = other_lines.copy()

    for x1, y1, x2, y2 in boxes:
        xc = ((x1 + x2) / 2) / w
        yc = ((y1 + y2) / 2) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h

        output_lines.append(
            f"5 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(output_lines) + "\n",
        encoding="utf-8"
    )


def main():
    global image_original, boxes, original_boxes
    global selected, history, mode, scale

    for split, name in TASKS:
        image_path = None

        for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
            p = IMAGE_DIR / split / (name + ext)
            if p.exists():
                image_path = p
                break

        label_path = LABEL_DIR / split / (name + ".txt")
        output_path = OUTPUT_DIR / split / (name + ".txt")

        if image_path is None or not label_path.exists():
            print("THIEU ANH HOAC NHAN:", name)
            continue

        raw = np.fromfile(str(image_path), dtype=np.uint8)
        image_original = cv2.imdecode(raw, cv2.IMREAD_COLOR)

        if image_original is None:
            print("KHONG DOC DUOC ANH:", name)
            continue

        boxes, other_lines = read_boxes(label_path)
        original_boxes = copy.deepcopy(boxes)
        history = []
        selected = -1
        mode = "edit"

        h, w = image_original.shape[:2]
        scale = min(2.0, 1100 / max(h, w))

        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window_name, mouse_callback)

        print("\n========================================")
        print("ANH:", name, "|", split)
        print("BOX STAIN BAN DAU:", len(boxes))
        print("A: Them box")
        print("E: Chinh sua box")
        print("D: Xoa box dang chon")
        print("U: Hoan tac")
        print("R: Khoi phuc box ban dau")
        print("ENTER: Luu")
        print("N: Bo qua")
        print("Q: Thoat")
        print("========================================")

        while True:
            cv2.imshow(window_name, render())
            key = cv2.waitKey(30) & 0xFF

            if key == ord("a"):
                mode = "add"
                print("CHE DO THEM BOX")

            elif key == ord("e"):
                mode = "edit"
                print("CHE DO CHINH SUA")

            elif key == ord("d"):
                if selected >= 0:
                    save_history()
                    del boxes[selected]
                    selected = -1
                    print("DA XOA BOX")

            elif key == ord("u"):
                if history:
                    boxes = history.pop()
                    selected = -1
                    print("DA HOAN TAC")

            elif key == ord("r"):
                save_history()
                boxes = copy.deepcopy(original_boxes)
                selected = -1
                print("DA KHOI PHUC BOX BAN DAU")

            elif key in (10, 13):
                save_labels(output_path, other_lines)
                print("DA LUU:", output_path)
                print("SO BOX STAIN:", len(boxes))
                break

            elif key == ord("n"):
                print("BO QUA:", name)
                break

            elif key == ord("q"):
                cv2.destroyAllWindows()
                print("DA THOAT.")
                return

        cv2.destroyAllWindows()

    print("\nHOAN TAT CHINH SUA 3 ANH.")


if __name__ == "__main__":
    main()
