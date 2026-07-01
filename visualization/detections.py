from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from vision_tools.detection.utils import yolo_to_xyxy
from vision_tools.config import COLORS


def _get_font(size=16):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except (IOError, OSError):
        return ImageFont.load_default()


def draw_yolo_boxes(image_path, label_path, output_path, class_names=None):
    from vision_tools.config import CLASS_NAMES

    class_names = class_names or CLASS_NAMES
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    img_width, img_height = img.size
    font = _get_font()
    label_path = Path(label_path)

    if not label_path.exists():
        img.save(output_path)
        return

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
            x1, y1, x2, y2 = yolo_to_xyxy(
                x_center, y_center, width, height, img_width, img_height
            )
            color = COLORS[class_id] if class_id < len(COLORS) else (255, 255, 255)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            name = (
                class_names[class_id]
                if class_id < len(class_names)
                else f"class_{class_id}"
            )
            draw.text((x1, y1 - 20), name, fill=color, font=font)

    img.save(output_path)


def draw_comparison(
    image_path,
    gt_boxes,
    gt_class_ids,
    pred_boxes,
    pred_class_ids,
    output_path,
    class_names=None,
    gt_color=(0, 255, 0),
    pred_color=(255, 0, 0),
    label_prefix="",
):
    from vision_tools.config import CLASS_NAMES

    class_names = class_names or CLASS_NAMES
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _get_font()

    for box, cid in zip(gt_boxes, gt_class_ids):
        if 0 <= cid < len(class_names):
            x1, y1, x2, y2 = [int(v) for v in box]
            draw.rectangle([x1, y1, x2, y2], outline=gt_color, width=3)
            draw.text((x1, y1 - 20), f"GT:{class_names[cid]}", fill=gt_color, font=font)

    for box, cid in zip(pred_boxes, pred_class_ids):
        if 0 <= cid < len(class_names):
            x1, y1, x2, y2 = [int(v) for v in box]
            draw.rectangle([x1, y1, x2, y2], outline=pred_color, width=2)
            label = f"{label_prefix}{class_names[cid]}"
            draw.text((x1, y1 - 20), label, fill=pred_color, font=font)

    img.save(output_path)
