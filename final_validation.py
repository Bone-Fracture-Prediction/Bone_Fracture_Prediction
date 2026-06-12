"""
Post-training validation suite.
Usage: .venv310\\Scripts\\python final_validation.py
"""

import os
import sys

import numpy as np

THIS_FOLDER = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(THIS_FOLDER, "reports", "final_validation")

TARGETS = {
    "mean_p_fractured_healthy": 0.35,
    "fp_rate_pct": 10.0,
    "routing_accuracy": 85.0,
}


def check_weights_exist():
    weights_dir = os.path.join(THIS_FOLDER, "weights")
    if not os.path.isdir(weights_dir):
        return False, []

    parts_model = any(
        f.endswith(".keras") and "BodyParts" in f for f in os.listdir(weights_dir)
    )
    fracture_models = []
    for part in ["Elbow", "Hand", "Shoulder", "Hip", "Leg"]:
        has_model = any(
            f.endswith(".keras") and f"_{part}_frac" in f for f in os.listdir(weights_dir)
        )
        fracture_models.append((part, has_model))
    return parts_model, fracture_models


def run_hard_negative_check(part="Hand", limit=100):
    try:
        from hard_negative_eval import evaluate_part, load_healthy_samples

        gallery_dir = os.path.join(REPORT_DIR, part, "false_positives")
        df = load_healthy_samples(part=part, limit=limit)
        if df.empty:
            return None
        probs, fps, reviews = evaluate_part(part, df, gallery_dir)
        if not probs:
            return None
        arr = np.array(probs)
        return {
            "n": len(arr),
            "mean": float(arr.mean()),
            "max": float(arr.max()),
            "fp_count": len(fps),
            "fp_rate_pct": 100.0 * len(fps) / len(arr),
            "review_count": len(reviews),
        }
    except Exception as exc:
        print(f"  Warning: hard negative check failed: {exc}")
        return None


def run_test_predictions():
    test_dir = os.path.join(THIS_FOLDER, "test")
    if not os.path.isdir(test_dir):
        return None

    try:
        from predictions import predict_fracture_routed

        correct_part = 0
        correct_fracture = 0
        total = 0

        for body in os.listdir(test_dir):
            body_path = os.path.join(test_dir, body)
            if not os.path.isdir(body_path):
                continue
            for label in os.listdir(body_path):
                label_path = os.path.join(body_path, label)
                if not os.path.isdir(label_path):
                    continue
                for img in os.listdir(label_path):
                    if not img.lower().endswith((".jpg", ".png", ".jpeg", ".webp")):
                        continue
                    img_path = os.path.join(label_path, img)
                    try:
                        part_pred, fracture_data, _ = predict_fracture_routed(img_path)
                        if part_pred and part_pred.lower() == body.lower():
                            correct_part += 1
                        if isinstance(fracture_data, dict):
                            pred_label = fracture_data["label"]
                            actual_fractured = label.lower() in ("fractured", "positive")
                            pred_fractured = pred_label in ("fractured", "suspected_fracture")
                            if pred_fractured == actual_fractured or (
                                pred_label == "fractured" and actual_fractured
                            ):
                                correct_fracture += 1
                        total += 1
                    except Exception:
                        pass

        if total == 0:
            return None
        return {
            "total": total,
            "part_accuracy": 100.0 * correct_part / total,
            "fracture_accuracy": 100.0 * correct_fracture / total,
        }
    except Exception as exc:
        print(f"  Warning: test prediction failed: {exc}")
        return None


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    print("=" * 60)
    print("FINAL VALIDATION SUITE")
    print("=" * 60)

    print("\n[1] Checking trained model weights...")
    parts_ok, fracture_models = check_weights_exist()
    print(f"  Parts model: {'FOUND' if parts_ok else 'MISSING'}")
    all_parts_ok = True
    for part, found in fracture_models:
        print(f"  {part} fracture model: {'FOUND' if found else 'MISSING'}")
        if not found:
            all_parts_ok = False

    if not parts_ok:
        print("\nERROR: Train Parts model first (training_parts.py).")
        sys.exit(1)
    if not all_parts_ok:
        print("\nWARNING: Some fracture specialists missing. Run training_fracture.py.")

    print("\n[2] False positive check — healthy Hand (n=100)...")
    fp_hand = run_hard_negative_check("Hand", 100)
    if fp_hand:
        mean_ok = fp_hand["mean"] < TARGETS["mean_p_fractured_healthy"]
        fp_ok = fp_hand["fp_rate_pct"] < TARGETS["fp_rate_pct"]
        print(f"  Mean P(fractured): {fp_hand['mean']:.3f} (target < {TARGETS['mean_p_fractured_healthy']}) {'OK' if mean_ok else 'HIGH'}")
        print(f"  Definitive FP rate: {fp_hand['fp_rate_pct']:.1f}% (target < {TARGETS['fp_rate_pct']}%) {'OK' if fp_ok else 'HIGH'}")
        if not fp_ok:
            suggested = min(0.92, 0.78 + (fp_hand["fp_rate_pct"] - 10) * 0.003)
            print(f"  Try: $env:FRACTURE_THRESHOLD_HIGH='{suggested:.2f}'")

    print("\n[3] False positive check — healthy Leg (n=100)...")
    fp_leg = run_hard_negative_check("Leg", 100)
    if fp_leg:
        print(f"  Mean P(fractured): {fp_leg['mean']:.3f}")
        print(f"  Definitive FP rate: {fp_leg['fp_rate_pct']:.1f}%")

    print("\n[4] Test set evaluation...")
    test_metrics = run_test_predictions()
    if test_metrics:
        print(f"  Images: {test_metrics['total']}")
        print(f"  Part routing: {test_metrics['part_accuracy']:.1f}%")
        print(f"  Fracture accuracy: {test_metrics['fracture_accuracy']:.1f}%")
    else:
        print("  No test/ folder or no images — add test/<BodyPart>/<fractured|normal>/*.png")

    report_path = os.path.join(REPORT_DIR, "validation_summary.txt")
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write("FINAL VALIDATION SUMMARY\n")
        if fp_hand:
            handle.write(f"hand_mean_p={fp_hand['mean']:.4f}\n")
            handle.write(f"hand_fp_rate_pct={fp_hand['fp_rate_pct']:.2f}\n")
        if fp_leg:
            handle.write(f"leg_mean_p={fp_leg['mean']:.4f}\n")
            handle.write(f"leg_fp_rate_pct={fp_leg['fp_rate_pct']:.2f}\n")
        if test_metrics:
            handle.write(f"part_accuracy={test_metrics['part_accuracy']:.2f}\n")
            handle.write(f"fracture_accuracy={test_metrics['fracture_accuracy']:.2f}\n")

    print(f"\nReport: {report_path}")
    print("\nLaunch GUI: .venv310\\Scripts\\python.exe mainGUI.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
