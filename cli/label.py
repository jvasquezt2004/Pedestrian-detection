import argparse
from vision_tools.labeling.yolo_teacher import YOLOTeacher
from vision_tools.config import CLASS_NAMES


def main():
    parser = argparse.ArgumentParser(
        description="Auto-label images using a pre-trained YOLO model"
    )
    parser.add_argument("-i", "--input", required=True, help="Input images directory")
    parser.add_argument("-o", "--output", required=True, help="Output labels directory")
    parser.add_argument(
        "-m",
        "--model",
        default="yolo12x.pt",
        help="Path to YOLO model (default: yolo12x.pt)",
    )
    parser.add_argument(
        "-l", "--limit", type=int, default=None, help="Limit number of images"
    )
    parser.add_argument(
        "-c",
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "--iou", type=float, default=0.45, help="IoU threshold for NMS (default: 0.45)"
    )
    parser.add_argument(
        "--device", type=str, default=None, help="Device to use (cuda/cpu/mps)"
    )
    parser.add_argument(
        "--classes", nargs="*", default=None, help="Target class names to filter"
    )

    args = parser.parse_args()
    class_names = args.classes if args.classes else CLASS_NAMES

    teacher = YOLOTeacher(
        model_path=args.model,
        class_names=class_names,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
    )
    teacher.label(args.input, args.output, args.limit)
