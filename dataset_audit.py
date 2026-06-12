"""
Dataset quality audit: class balance, duplicates, split leakage, and optional mislabel hints.

Run: .venv310\\Scripts\\python dataset_audit.py
"""

import hashlib
import os
import sys
from collections import defaultdict

import pandas as pd
from sklearn.model_selection import train_test_split

from training_data import filter_valid_images, print_dataset_summary

THIS_FOLDER = os.path.dirname(os.path.abspath(__file__))
FRACATLAS_DIR = os.environ.get("FRACATLAS_DIR", r"D:/MINOR PROJECT 2/Datasets/FracAtlas")
CSV_PATH = os.path.join(FRACATLAS_DIR, "dataset.csv")
FRACATLAS_IMAGES_DIR = os.path.join(FRACATLAS_DIR, "images")
NON_FRACTURED_DIR = os.path.join(FRACATLAS_IMAGES_DIR, "Non_fractured")
REPORT_DIR = os.path.join(THIS_FOLDER, "reports", "dataset_audit")


def _file_hash(path, block_size=65536):
    digest = hashlib.md5()
    try:
        with open(path, "rb") as handle:
            while True:
                block = handle.read(block_size)
                if not block:
                    break
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


def _basename_key(path):
    return os.path.basename(path).lower()


def load_fracatlas_binary():
    if not os.path.exists(CSV_PATH):
        print(f"FracAtlas CSV not found: {CSV_PATH}")
        return pd.DataFrame(columns=["Filepath", "Label", "body_part"])

    df = pd.read_csv(CSV_PATH)

    def path_for(row):
        folder = "Fractured" if row["fractured"] == 1 else "Non_fractured"
        return os.path.join(FRACATLAS_IMAGES_DIR, folder, row["image_id"])

    def body_part(row):
        for part in ("hand", "shoulder", "leg", "hip", "elbow"):
            if part in df.columns and row.get(part, 0) == 1:
                return part.capitalize()
        return "Mixed"

    df["Filepath"] = df.apply(path_for, axis=1)
    df["Label"] = df["fractured"].apply(lambda x: "fractured" if x == 1 else "normal")
    df["body_part"] = df.apply(body_part, axis=1)
    df = df[df["Filepath"].map(os.path.exists)]
    return df[["Filepath", "Label", "body_part"]]


def find_duplicates(df):
    by_hash = defaultdict(list)
    by_name = defaultdict(list)
    for path in df["Filepath"]:
        file_hash = _file_hash(path)
        if file_hash:
            by_hash[file_hash].append(path)
        by_name[_basename_key(path)].append(path)

    content_dupes = {h: paths for h, paths in by_hash.items() if len(paths) > 1}
    name_dupes = {n: paths for n, paths in by_name.items() if len(paths) > 1}
    return content_dupes, name_dupes


def cross_label_duplicates(df):
    """Same file hash appearing under both fractured and normal labels."""
    label_by_hash = {}
    conflicts = []
    for _, row in df.iterrows():
        file_hash = _file_hash(row["Filepath"])
        if not file_hash:
            continue
        if file_hash in label_by_hash and label_by_hash[file_hash] != row["Label"]:
            conflicts.append((file_hash, label_by_hash[file_hash], row["Label"], row["Filepath"]))
        else:
            label_by_hash[file_hash] = row["Label"]
    return conflicts


def split_overlap(train_df, val_df):
    train_paths = set(train_df["Filepath"])
    val_paths = set(val_df["Filepath"])
    path_overlap = train_paths & val_paths

    train_names = {_basename_key(p) for p in train_paths}
    val_names = {_basename_key(p) for p in val_paths}
    name_overlap = train_names & val_names
    return path_overlap, name_overlap


def audit_non_fractured_folder():
    print("\n--- FracAtlas Non_fractured folder ---")
    if not os.path.isdir(NON_FRACTURED_DIR):
        print(f"Directory not found: {NON_FRACTURED_DIR}")
        return

    files = [
        os.path.join(NON_FRACTURED_DIR, name)
        for name in os.listdir(NON_FRACTURED_DIR)
        if os.path.isfile(os.path.join(NON_FRACTURED_DIR, name))
    ]
    print(f"File count: {len(files)}")
    df = pd.DataFrame({"Filepath": files, "Label": "normal"})
    total = len(df)
    valid_df, skipped = filter_valid_images(df, show_warnings=False)
    print_dataset_summary("Non_fractured on-disk", total, valid_df, skipped)


def print_folder_distribution(df, column="body_part"):
    if column not in df.columns:
        return
    print(f"\nPer-{column} distribution:")
    grouped = df.groupby([column, "Label"]).size().unstack(fill_value=0)
    print(grouped.to_string())


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    print("=" * 60)
    print("FRACTURE DATASET AUDIT")
    print("=" * 60)

    df = load_fracatlas_binary()
    if df.empty:
        print("No FracAtlas data loaded; check FRACATLAS_DIR / CSV_PATH.")
        sys.exit(1)

    total = len(df)
    df, skipped = filter_valid_images(df, show_warnings=True)
    print_dataset_summary("FracAtlas (all body parts)", total, df, skipped)
    print_folder_distribution(df, "body_part")

    content_dupes, name_dupes = find_duplicates(df)
    print(f"\nContent-hash duplicate groups: {len(content_dupes)}")
    print(f"Basename duplicate groups: {len(name_dupes)}")

    conflicts = cross_label_duplicates(df)
    print(f"Cross-label hash conflicts (same image, different label): {len(conflicts)}")
    for item in conflicts[:10]:
        print(f"  {item}")

    stratify = df["Label"] if df["Label"].value_counts().min() > 1 else None
    train_df, val_df = train_test_split(
        df, train_size=0.8, random_state=2, stratify=stratify
    )
    path_overlap, name_overlap = split_overlap(train_df, val_df)
    print(f"\nTrain/val path overlap: {len(path_overlap)}")
    print(f"Train/val basename overlap (near-duplicate leakage risk): {len(name_overlap)}")

    audit_non_fractured_folder()

    report_path = os.path.join(REPORT_DIR, "audit_summary.txt")
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write(f"valid_images={len(df)}\n")
        handle.write(f"skipped_corrupt={len(skipped)}\n")
        handle.write(f"content_duplicate_groups={len(content_dupes)}\n")
        handle.write(f"basename_duplicate_groups={len(name_dupes)}\n")
        handle.write(f"cross_label_conflicts={len(conflicts)}\n")
        handle.write(f"train_val_path_overlap={len(path_overlap)}\n")
        handle.write(f"train_val_basename_overlap={len(name_overlap)}\n")
    print(f"\nSummary written to {report_path}")


if __name__ == "__main__":
    main()
