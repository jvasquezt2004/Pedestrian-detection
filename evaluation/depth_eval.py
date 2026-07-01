import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def compute_stats(values, true_values=None):
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "mape": None,
        }
    arr = np.array(values)
    stats = {
        "count": len(arr),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }
    if true_values is not None and len(true_values) == len(values):
        true_arr = np.array(true_values)
        pct_errors = np.abs(arr) / true_arr * 100
        stats["mape"] = float(np.mean(pct_errors))
    return stats


def calibrate_scale(predictions, ground_truth):
    refs = [(p, g) for p, g in zip(predictions, ground_truth) if g > 0 and p > 0]
    if not refs:
        return 1.0
    pred_arr = np.array([p for p, g in refs])
    gt_arr = np.array([g for p, g in refs])
    return float(np.median(gt_arr / pred_arr))


def load_depth_results(csv_path):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return []
    rows = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "image": row["image"],
                    "class": row["class"],
                    "family": row["family"],
                    "true_distance": float(row["true_distance"]),
                    "predicted_distance": float(row["predicted_distance"]),
                    "error_m": float(row["error_m"]),
                }
            )
    return rows


def compute_family_stats(rows, families=None):
    families = families or ["person", "bike", "car"]
    family_stats = defaultdict(list)
    family_true = defaultdict(list)

    for row in rows:
        family_stats[row["family"]].append(row["error_m"])
        family_true[row["family"]].append(row["true_distance"])

    results = {}
    all_errors = []
    all_true = []
    for family in families:
        if family in family_stats:
            s = compute_stats(family_stats[family], family_true[family])
            all_errors.extend(family_stats[family])
            all_true.extend(family_true[family])
            results[family] = s

    overall = compute_stats(all_errors, all_true) if all_errors else {}
    return results, overall


def compare_models(csv_paths, output_dir="results"):
    from pathlib import Path

    all_results = {}
    for name, path in csv_paths.items():
        rows = load_depth_results(path)
        if rows:
            all_results[name] = rows

    if not all_results:
        print("No result files found")
        return

    for model_name, rows in all_results.items():
        print(f"\n{'=' * 70}")
        print(f"Model: {model_name}")
        print(f"Total predictions: {len(rows)}")
        family_results, overall = compute_family_stats(rows)
        print(
            f"\n{'Family':<12} {'Count':>6} {'Mean Err':>10} {'Median Err':>10} {'MAPE':>8}"
        )
        print("-" * 50)
        for family, stats in family_results.items():
            print(
                f"{family:<12} {stats['count']:>6} {stats['mean']:>10.4f} {stats['median']:>10.4f} {stats['mape']:>8.2f}"
            )
        if overall:
            print("-" * 50)
            print(
                f"{'OVERALL':<12} {overall['count']:>6} {overall['mean']:>10.4f} {overall['median']:>10.4f} {overall['mape']:>8.2f}"
            )

    print("\nModel Ranking (by MAPE):")
    ranking = []
    for model_name, rows in all_results.items():
        errors = [r["error_m"] for r in rows]
        true_dists = [r["true_distance"] for r in rows]
        mape = float(np.mean(np.abs(np.array(errors)) / np.array(true_dists) * 100))
        ranking.append((model_name, mape, len(errors)))

    ranking.sort(key=lambda x: x[1])
    for rank, (name, mape, count) in enumerate(ranking, 1):
        print(f"  {rank}. {name:<30} MAPE: {mape:.2f}%  ({count} predictions)")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "analysis_summary.csv"
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "model", "mape_percent", "num_predictions"])
        for rank, (name, mape, count) in enumerate(ranking, 1):
            writer.writerow([rank, name, round(mape, 2), count])
    print(f"\nRanking saved to: {summary_path}")
