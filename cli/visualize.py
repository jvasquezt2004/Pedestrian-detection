import argparse
import os
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from vision_tools.detection.detector import YOLODetector
from vision_tools.detection.utils import parse_yolo_labels
from vision_tools.visualization.detections import draw_comparison
from vision_tools.config import CLASS_NAMES


def main():
    parser = argparse.ArgumentParser(
        description="Visualize GT labels and model predictions"
    )
    parser.add_argument("-i", "--images", required=True, help="Input images directory")
    parser.add_argument(
        "-l", "--labels", required=True, help="Ground truth labels directory"
    )
    parser.add_argument(
        "-m", "--models", nargs="+", default=None, help="Model paths for predictions"
    )
    parser.add_argument(
        "-o", "--output", required=True, help="Output visualizations directory"
    )
    parser.add_argument(
        "-n", "--num-images", type=int, default=20, help="Number of images to visualize"
    )

    args = parser.parse_args()

    images_dir = Path(args.images)
    labels_dir = Path(args.labels)
    output_dir = Path(args.output)

    if not images_dir.exists():
        print(f"Error: Images folder not found")
        return
    if not labels_dir.exists():
        print(f"Error: Labels folder not found")
        return

    os.makedirs(output_dir, exist_ok=True)

    image_files = sorted(images_dir.glob("*.jpg"))[: args.num_images]
    print(f"Processing {len(image_files)} images...")

    detectors = []
    if args.models:
        for model_path in args.models:
            detectors.append(
                (Path(model_path).stem, YOLODetector(model_path, class_names=CLASS_NAMES))
            )

    for img_path in tqdm(image_files, desc="Visualizing"):
        label_path = labels_dir / (img_path.stem + ".txt")
        img = Image.open(img_path).convert("RGB")
        img_width, img_height = img.size

        gt_boxes, gt_class_ids = parse_yolo_labels(label_path, img_width, img_height)

        for model_name, detector in detectors:
            detections = detector.predict(img)
            pred_boxes = [d["bbox"] for d in detections]
            pred_class_ids = [d["class_id"] for d in detections]

            out_path = output_dir / f"{img_path.stem}_{model_name}.jpg"
            draw_comparison(
                img_path,
                gt_boxes,
                gt_class_ids,
                pred_boxes,
                pred_class_ids,
                out_path,
                CLASS_NAMES,
                gt_color=(0, 255, 0),
                pred_color=(255, 0, 0),
                label_prefix=f"{model_name}:",
            )

    print(f"Visualizations saved to: {output_dir}")
