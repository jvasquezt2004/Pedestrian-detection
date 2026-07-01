import argparse
from pathlib import Path

from vision_tools.evaluation.map_eval import evaluate_models, save_results_csv
from vision_tools.config import CLASS_NAMES


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO models with custom mAP")
    parser.add_argument("-i", "--images", required=True, help="Input images directory")
    parser.add_argument(
        "-l", "--labels", required=True, help="Ground truth labels directory"
    )
    parser.add_argument(
        "-m", "--models", nargs="+", required=True, help="Model paths to evaluate"
    )
    parser.add_argument(
        "-c",
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "-o", "--output", type=str, default=None, help="Output CSV path"
    )
    parser.add_argument("--device", type=str, default=None, help="Device to use")

    args = parser.parse_args()

    images_dir = Path(args.images)
    labels_dir = Path(args.labels)

    if not images_dir.exists():
        print(f"Error: Images folder '{images_dir}' not found")
        return
    if not labels_dir.exists():
        print(f"Error: Labels folder '{labels_dir}' not found")
        return

    image_files = list(images_dir.glob("*.jpg"))
    print(f"Evaluation: {len(image_files)} images")
    print(f"Classes: {CLASS_NAMES}")
    print(f"Confidence: {args.conf}")
    print()

    results = evaluate_models(args.models, images_dir, labels_dir, conf=args.conf)

    if len(results) > 1:
        print("=" * 67)
        print("MODEL COMPARISON")
        print("=" * 67)
        print(
            f"{'Model':<20} | {'mAP@0.5':>10} | {'mAP@0.5:0.95':>14} | {'Precision':>10} | {'Recall':>7}"
        )
        print("-" * 67)
        for res in results:
            print(
                f"{res['model']:<20} | {res['map50']:>10.4f} | {res['map']:>14.4f} | {res['precision']:>10.4f} | {res['recall']:>7.4f}"
            )
        print("=" * 67)

        save_results_csv(results, args.output)
