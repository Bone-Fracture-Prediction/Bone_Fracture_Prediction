"""
Label verification for fracture training.

Ensures folder paths and CSV metadata agree with assigned labels:
  fractured  -> Fractured/, positive*, fracture*, etc.
  normal     -> Non_fractured/, normal/, healthy/, negative*, etc.
"""

import os
import re

import pandas as pd

FRACTURE_LABELS = ("fractured", "normal")

# Order matters: check non-fractured patterns before generic "fractur"
_NORMAL_MARKERS = (
    "non_fractured",
    "non-fractured",
    "not fractured",
    "not_fractured",
    "unfractured",
    "healthy",
    "negative",
    "normal",
    "no_fracture",
    "no fracture",
)

_FRACTURED_MARKERS = (
    "fractured",
    "fracture",
    "positive",
    "broken",
    "comminuted",
    "simple bone fracture",
)

_CSV_PATH = os.environ.get(
    "FRACATLAS_CSV",
    r"D:/MINOR PROJECT 2/Datasets/FracAtlas/dataset.csv",
)


def _normalize_path(path):
    return os.path.normpath(path).replace("\\", "/").lower()


def infer_label_from_path(filepath):
    """
    Infer expected label from directory / filename conventions.
    Returns 'fractured', 'normal', or None if ambiguous.
    """
    path = _normalize_path(filepath)

    for marker in _NORMAL_MARKERS:
        if marker in path:
            return "normal"

    for marker in _FRACTURED_MARKERS:
        if marker in path:
            return "fractured"

    return None


def _load_fracatlas_lookup():
    if not os.path.isfile(_CSV_PATH):
        return {}
    df = pd.read_csv(_CSV_PATH)
    if "image_id" not in df.columns or "fractured" not in df.columns:
        return {}
    lookup = {}
    for _, row in df.iterrows():
        image_id = str(row["image_id"])
        lookup[image_id.lower()] = "fractured" if int(row["fractured"]) == 1 else "normal"
    return lookup


def infer_label_from_fracatlas_csv(filepath, lookup=None):
    if lookup is None:
        lookup = _load_fracatlas_lookup()
    if not lookup:
        return None
    basename = os.path.basename(filepath).lower()
    return lookup.get(basename)


def expected_label_for_path(filepath, fracatlas_lookup=None):
    """Best-effort expected label using path rules then FracAtlas CSV."""
    path_label = infer_label_from_path(filepath)
    csv_label = infer_label_from_fracatlas_csv(filepath, fracatlas_lookup)
    if path_label and csv_label and path_label != csv_label:
        return path_label, "path_csv_conflict"
    if path_label:
        return path_label, "path"
    if csv_label:
        return csv_label, "csv"
    return None, "unknown"


def verify_and_filter_labels(df, strict=True, verbose=True):
    """
    Drop or fix rows where Label disagrees with path/CSV inference.

    strict=True: remove mismatched rows (recommended for training).
    """
    if df.empty:
        return df.copy(), {"removed": 0, "mismatches": []}

    lookup = _load_fracatlas_lookup()
    kept = []
    mismatches = []
    source_counts = {"path": 0, "csv": 0, "unknown": 0, "path_csv_conflict": 0}

    for _, row in df.iterrows():
        path = str(row["Filepath"])
        assigned = str(row["Label"])
        expected, source = expected_label_for_path(path, lookup)
        source_counts[source] = source_counts.get(source, 0) + 1

        if expected is None:
            if strict:
                mismatches.append((path, assigned, None, "no_inference"))
                continue
            kept.append(row.to_dict())
            continue

        if assigned != expected:
            mismatches.append((path, assigned, expected, source))
            if not strict:
                row = row.copy()
                row["Label"] = expected
                kept.append(row.to_dict())
            continue

        kept.append(row.to_dict())

    result = pd.DataFrame(kept) if kept else df.iloc[0:0].copy()
    if verbose:
        print_label_audit(df, result, mismatches, source_counts)

    return result.reset_index(drop=True), {
        "removed": len(df) - len(result),
        "mismatches": mismatches,
        "source_counts": source_counts,
    }


def print_label_audit(original, filtered, mismatches, source_counts):
    print("\n--- Label verification audit ---")
    print(f"Rows before: {len(original)}")
    print(f"Rows after:  {len(filtered)}")
    print(f"Removed mismatches: {len(mismatches)}")
    print(f"Inference sources: {source_counts}")

    if not original.empty and "Label" in original.columns:
        print("\nClass distribution BEFORE:")
        for label, count in original["Label"].value_counts().sort_index().items():
            print(f"  {label}: {count}")

    if not filtered.empty:
        print("\nClass distribution AFTER (used for training):")
        for label, count in filtered["Label"].value_counts().sort_index().items():
            print(f"  {label}: {count}")

    print("\nLabel mapping rules:")
    print("  fractured (index 0) <- Fractured/, positive*, fracture*, CSV fractured=1")
    print("  normal    (index 1) <- Non_fractured/, normal/, healthy/, CSV fractured=0")

    if mismatches:
        print(f"\nFirst {min(15, len(mismatches))} mismatches (assigned -> expected):")
        for path, assigned, expected, source in mismatches[:15]:
            name = os.path.basename(path)
            print(f"  [{source}] {name}: assigned={assigned} expected={expected}")


def audit_old_dataset_folders(body_root):
    """Print old Dataset folder names so positive/negative naming is visible."""
    if not os.path.isdir(body_root):
        return
    print(f"\n--- Old dataset folder scan: {body_root} ---")
    for part in os.listdir(body_root):
        part_path = os.path.join(body_root, part)
        if not os.path.isdir(part_path):
            continue
        status_names = set()
        for patient in os.listdir(part_path):
            patient_path = os.path.join(part_path, patient)
            if not os.path.isdir(patient_path):
                continue
            for status in os.listdir(patient_path):
                status_names.add(status)
        inferred = {
            s: ("fractured" if "positive" in s.lower() else "normal")
            for s in status_names
        }
        print(f"  {part}: {inferred}")
