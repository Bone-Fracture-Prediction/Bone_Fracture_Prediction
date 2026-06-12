"""
Hard-negative evaluation on healthy X-rays: false-positive report and confidence histogram.

Run: .venv310\\Scripts\\python hard_negative_eval.py [--part Hand] [--limit 200]
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Suppress the custom metric registration error — eval only needs predictions
try:
    from training_metrics import specificity_metric  # noqa
except AttributeError:
    pass  # safe to ignore during eval-only runs

from inference_config import FRACTURE_THRESHOLD_HIGH
from predictions import predict_fracture, predict_parts_with_probs
from training_fracture import (
    FRACATLAS_IMAGES_DIR,
    _filter_images,
    get_frac_part_data,
    get_old_part_data,
)

THIS_FOLDER = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(THIS_FOLDER, "reports", "hard_negatives")


def load_healthy_samples(part=None, limit=None):
    frames = []
    if part:
        frames.append(get_old_part_data(part))
        frames.append(get_frac_part_data(part))
    else:
        non_frac = os.path.join(FRACATLAS_IMAGES_DIR, "Non_fractured")
        if os.path.isdir(non_frac):
            paths = [
                os.path.join(non_frac, name)
                for name in os.listdir(non_frac)
                if os.path.isfile(os.path.join(non_frac, name))
            ]
            frames.append(pd.DataFrame({"Filepath": paths, "Label": "normal"}))

    df = _filter_images(pd.concat(frames, ignore_index=True))
    df = df[df["Label"] == "normal"].drop_duplicates(subset=["Filepath"]).reset_index(drop=True)

    if limit and len(df) > limit:
        df = df.sample(limit, random_state=42).reset_index(drop=True)
    return df


def evaluate_part(part, df, gallery_dir):
    os.makedirs(gallery_dir, exist_ok=True)
    fractured_probs = []
    false_positives = []
    review_flags = []
    skipped = 0

    for _, row in df.iterrows():
        path = row["Filepath"]
        try:
            # Score with the requested specialist (fair FP test for that body part).
            fracture = predict_fracture(path, part, debug=False)
            body, _, _ = predict_parts_with_probs(path, debug=False)
            if body is None:
                body = part
        except Exception as exc:
            skipped += 1
            print(f"SKIP {path}: {exc}")
            continue

        if not isinstance(fracture, dict):
            continue

        p_frac = fracture["probabilities"]["fractured"]
        fractured_probs.append(p_frac)
        label = fracture["label"]
        crack_sev = fracture.get("crack_analysis", {}).get("severity", "n/a")

        if label == "fractured":
            false_positives.append((path, body, p_frac, label, crack_sev))
        elif label in ("possibly_normal", "suspected_fracture") and p_frac >= FRACTURE_THRESHOLD_HIGH:
            review_flags.append((path, body, p_frac, label, crack_sev))

    if skipped:
        print(f"Skipped {skipped} unreadable images.")
    return fractured_probs, false_positives, review_flags


def main():
    parser = argparse.ArgumentParser(description="Hard-negative false positive evaluation")
    parser.add_argument("--part", default="Hand", help="Body part fracture model to route through")
    parser.add_argument("--limit", type=int, default=200, help="Max healthy images to score")
    args = parser.parse_args()

    os.makedirs(REPORT_DIR, exist_ok=True)
    df = load_healthy_samples(part=args.part, limit=args.limit)
    if df.empty:
        print("No healthy samples found.")
        sys.exit(1)

    print(f"Evaluating {len(df)} healthy images (part={args.part})...")
    print(f"Fracture threshold (high): {FRACTURE_THRESHOLD_HIGH}")
    probs, false_positives, review_flags = evaluate_part(
        args.part, df, os.path.join(REPORT_DIR, args.part, "false_positives")
    )

    if not probs:
        print("No predictions produced (check models in weights/).")
        sys.exit(1)

    probs_arr = np.array(probs)
    fp_rate = 100.0 * len(false_positives) / len(probs_arr)
    review_rate = 100.0 * len(review_flags) / len(probs_arr)
    print(f"\nP(fractured) on healthy images:")
    print(f"  mean={probs_arr.mean():.4f}  median={np.median(probs_arr):.4f}")
    print(f"  max={probs_arr.max():.4f}  >0.5: {(probs_arr > 0.5).sum()}  >0.75: {(probs_arr > 0.75).sum()}")
    print(f"  definitive false positives (label=fractured): {len(false_positives)} ({fp_rate:.1f}%)")
    print(f"  high-risk review flags (suspected + P>={FRACTURE_THRESHOLD_HIGH}): {len(review_flags)} ({review_rate:.1f}%)")
    print(f"  target: mean < 0.35, definitive FP rate < 10%")

    hist_path = os.path.join(REPORT_DIR, f"{args.part}_confidence_hist.png")
    plt.figure(figsize=(8, 4))
    plt.hist(probs_arr, bins=30, color="#4a90d9", edgecolor="white")
    plt.axvline(FRACTURE_THRESHOLD_HIGH, color="red", linestyle="--", label=f"threshold={FRACTURE_THRESHOLD_HIGH}")
    plt.xlabel("P(fractured)")
    plt.ylabel("Count")
    plt.title(f"Healthy X-ray scores ({args.part})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(hist_path, dpi=120)
    plt.close()

    report_path = os.path.join(REPORT_DIR, f"{args.part}_false_positives.txt")
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write(f"healthy_samples={len(df)}\n")
        handle.write(f"scored={len(probs_arr)}\n")
        handle.write(f"false_positives={len(false_positives)}\n")
        handle.write(f"false_positive_rate_pct={fp_rate:.2f}\n")
        handle.write(f"review_flags={len(review_flags)}\n")
        handle.write(f"review_flag_rate_pct={review_rate:.2f}\n")
        handle.write(f"mean_p_fractured={probs_arr.mean():.6f}\n")
        handle.write(f"threshold_high={FRACTURE_THRESHOLD_HIGH}\n\n")
        handle.write("# definitive false positives\n")
        for path, body, p_frac, label, crack_sev in sorted(false_positives, key=lambda x: -x[2])[:100]:
            handle.write(f"{p_frac:.4f}\t{label}\t{crack_sev}\t{body}\t{path}\n")
        handle.write("\n# review flags\n")
        for path, body, p_frac, label, crack_sev in sorted(review_flags, key=lambda x: -x[2])[:100]:
            handle.write(f"{p_frac:.4f}\t{label}\t{crack_sev}\t{body}\t{path}\n")

    print(f"Histogram: {hist_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
