import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from vision_tools.config import CLASS_NAMES, IOU_THRESHOLDS
from vision_tools.detection.utils import parse_yolo_labels, box_iou
from vision_tools.model_io import load_yolo


def evaluate_at_iou(model, images_dir, labels_dir, target_classes, conf, iou_threshold):
    conf = float(conf)
    iou_threshold = float(iou_threshold)
    image_files = sorted(images_dir.glob("*.jpg"))
    class_stats = {
        cid: {"tp": 0, "fp": 0, "fn": 0} for cid in range(len(target_classes))
    }

    for img_path in tqdm(image_files, desc=f"IoU {iou_threshold:.2f}", leave=False):
        img = Image.open(img_path)
        img_width, img_height = img.size

        gt_path = labels_dir / (img_path.stem + ".txt")
        gt_boxes, gt_class_ids = parse_yolo_labels(gt_path, img_width, img_height)

        results = model.predict(img, conf=conf, verbose=False)

        pred_boxes = []
        pred_class_ids = []

        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for cls_id, box in zip(boxes.cls, boxes.xyxy):
                cid = int(cls_id)
                class_name = model.names.get(cid, None)
                if class_name in target_classes:
                    pred_boxes.append(box.cpu().numpy())
                    pred_class_ids.append(CLASS_NAMES.index(class_name))

        matched = [False] * len(pred_boxes)
        gt_matched = [False] * len(gt_boxes)

        for gt_idx, (gt_box, gt_cid) in enumerate(zip(gt_boxes, gt_class_ids)):
            if gt_cid >= len(target_classes):
                continue

            best_iou = 0
            best_pred_idx = -1

            for pred_idx, (pred_box, pred_cid, matched_flag) in enumerate(
                zip(pred_boxes, pred_class_ids, matched)
            ):
                if matched_flag or pred_cid != gt_cid:
                    continue
                iou = box_iou(gt_box, pred_box)
                if iou > best_iou:
                    best_iou = iou
                    best_pred_idx = pred_idx

            if best_pred_idx >= 0 and best_iou >= iou_threshold:
                matched[best_pred_idx] = True
                gt_matched[gt_idx] = True
                class_stats[gt_cid]["tp"] += 1

        for pred_idx, (pred_cid, is_matched) in enumerate(zip(pred_class_ids, matched)):
            if not is_matched and pred_cid < len(target_classes):
                class_stats[pred_cid]["fp"] += 1

        for gt_idx, (gt_cid, is_matched) in enumerate(zip(gt_class_ids, gt_matched)):
            if not is_matched and gt_cid < len(target_classes):
                class_stats[gt_cid]["fn"] += 1

    return class_stats


def evaluate_model(model, images_dir, labels_dir, target_classes=None, conf=0.25):
    target_classes = target_classes or set(CLASS_NAMES)
    all_stats = {}
    class_aps = {cid: [] for cid in range(len(CLASS_NAMES))}

    for iou_thresh in tqdm(IOU_THRESHOLDS, desc="IoU thresholds"):
        class_stats = evaluate_at_iou(
            model, images_dir, labels_dir, target_classes, conf, iou_thresh
        )
        all_stats[iou_thresh] = class_stats

        for cid in range(len(CLASS_NAMES)):
            tp = class_stats[cid]["tp"]
            fp = class_stats[cid]["fp"]
            fn = class_stats[cid]["fn"]
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            class_aps[cid].append(precision)

    class_map50 = []
    class_map = []
    for cid in range(len(CLASS_NAMES)):
        aps = class_aps[cid]
        if aps:
            class_map50.append(aps[0])
            class_map.append(np.mean(aps))
        else:
            class_map50.append(0.0)
            class_map.append(0.0)

    overall_tp = sum(all_stats[0.5][cid]["tp"] for cid in range(len(CLASS_NAMES)))
    overall_fp = sum(all_stats[0.5][cid]["fp"] for cid in range(len(CLASS_NAMES)))
    overall_fn = sum(all_stats[0.5][cid]["fn"] for cid in range(len(CLASS_NAMES)))

    return {
        "class_map50": class_map50,
        "class_map": class_map,
        "overall_tp": overall_tp,
        "overall_fp": overall_fp,
        "overall_fn": overall_fn,
        "all_stats": all_stats,
    }


def print_results(model_name, eval_results):
    class_map50 = eval_results["class_map50"]
    class_map = eval_results["class_map"]
    overall_tp = eval_results["overall_tp"]
    overall_fp = eval_results["overall_fp"]
    overall_fn = eval_results["overall_fn"]

    map50 = np.mean(class_map50) if class_map50 else 0.0
    map_val = np.mean(class_map) if class_map else 0.0
    precision = (
        overall_tp / (overall_tp + overall_fp) if (overall_tp + overall_fp) > 0 else 0.0
    )
    recall = (
        overall_tp / (overall_tp + overall_fn) if (overall_tp + overall_fn) > 0 else 0.0
    )

    print("=" * 67)
    print(f"Model: {model_name}")
    print("=" * 67)
    print(
        f"{'Class':<12} | {'TP':>4} | {'FP':>4} | {'FN':>4} | {'Precision':>9} | {'Recall':>7}"
    )
    print("-" * 67)

    for i, class_name in enumerate(CLASS_NAMES):
        stats = eval_results["all_stats"][0.5][i]
        tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        print(
            f"{class_name:<12} | {tp:>4} | {fp:>4} | {fn:>4} | {prec:>9.4f} | {rec:>7.4f}"
        )

    print("-" * 67)
    print(
        f"{'OVERALL':<12} | {overall_tp:>4} | {overall_fp:>4} | {overall_fn:>4} | {precision:>9.4f} | {recall:>7.4f}"
    )
    print("=" * 67)
    print(f"mAP@0.5:     {map50:.4f}")
    print(f"mAP@0.5:0.95: {map_val:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print()

    return {
        "model": model_name,
        "map50": map50,
        "map": map_val,
        "precision": precision,
        "recall": recall,
    }


def save_results_csv(results_summary, output_path=None):
    if output_path is None:
        output_path = Path(
            f"eval_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["model", "map50", "map", "precision", "recall"]
        )
        writer.writeheader()
        writer.writerows(results_summary)
    print(f"Results saved to: {output_path}")
    return output_path


def evaluate_models(model_paths, images_dir, labels_dir, conf=0.25):
    results_summary = []

    for model_path in model_paths:
        model_name = Path(model_path).name
        print(f"Loading model: {model_path}")
        model = load_yolo(model_path)

        eval_results = evaluate_model(
            model, images_dir, labels_dir, set(CLASS_NAMES), conf=conf
        )

        summary = print_results(model_name, eval_results)
        results_summary.append(summary)

    return results_summary
