"""
Run Step 1–3 validation checks (smoke test, hard negatives, dataset audit).

Usage: .venv310\\Scripts\\python run_validation.py [--skip-inference]
"""

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.path.join(ROOT, ".venv310", "Scripts", "python.exe")
if not os.path.exists(PYTHON):
    PYTHON = sys.executable


def run(cmd, label):
    print(f"\n{'=' * 60}\n{label}\n{'=' * 60}")
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        print(f"FAILED: {label} (exit {result.returncode})")
        return False
    return True


def smoke_test():
    code = """
from crack_detection import analyze_cracks, analyze_cracks_from_gray
from crack_segmentation import segment_cracks
from advanced_enhancer import enhance_grayscale_array
from medical_image import load_xray_grayscale
import os, numpy as np

candidates = []
for folder in ('test', 'assets', 'Dataset'):
    if not os.path.isdir(folder):
        continue
    for name in os.listdir(folder):
        if name.lower().endswith(('.jpg', '.png', '.jpeg', '.webp')):
            candidates.append(os.path.join(folder, name))

if candidates:
    path = candidates[0]
    r = analyze_cracks(path)
    gray = load_xray_grayscale(path)
    mask = segment_cracks(gray)
    print('image:', path)
else:
    g = np.full((224, 224), 120, dtype=np.uint8)
    g[80:140, 60:180] = 40
    r = analyze_cracks_from_gray(g, enhance_grayscale_array(g))
    mask = segment_cracks(g)
    print('image: synthetic')

print('crack_score:', round(r.crack_score, 4))
print('severity:', r.severity)
print('curved_score:', round(r.curved_score, 4))
print('mask pixels:', int((mask > 0).sum()))
print('ALL OK')
"""
    return run([PYTHON, "-c", code], "Step 1 — crack smoke test")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-inference", action="store_true", help="Skip hard_negative_eval (slow)")
    parser.add_argument("--limit", type=int, default=50, help="Healthy images per part for FP check")
    args = parser.parse_args()

    ok = smoke_test()
    ok = run([PYTHON, "verify_training_labels.py"], "Step 3 — verify_training_labels") and ok
    ok = run([PYTHON, "dataset_audit.py"], "Step 3 — dataset_audit") and ok

    if not args.skip_inference:
        for part in ("Hand", "Leg"):
            ok = run(
                [PYTHON, "hard_negative_eval.py", "--part", part, "--limit", str(args.limit)],
                f"Step 2 — hard_negative_eval ({part})",
            ) and ok

    print("\n" + ("All validation steps passed." if ok else "Some steps failed — see output above."))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
