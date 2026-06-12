"""
Dataset balancing and patient-level split utility.
Run BEFORE training to reduce Leg vs Hand imbalance.

Usage: .venv310\\Scripts\\python data_balancer.py
"""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

THIS_FOLDER = os.path.dirname(os.path.abspath(__file__))
FRACATLAS_DIR = os.environ.get("FRACATLAS_DIR", r"D:/MINOR PROJECT 2/Datasets/FracAtlas")
CSV_PATH = os.path.join(FRACATLAS_DIR, "dataset.csv")
FRACATLAS_IMAGES_DIR = os.path.join(FRACATLAS_DIR, "images")
OLD_DATASET_DIR = os.path.join(THIS_FOLDER, "Dataset")
REPORT_DIR = os.path.join(THIS_FOLDER, "reports", "data_balance")

BODY_COLUMNS = ["hand", "elbow", "shoulder", "hip", "leg"]
BODY_LABELS = {
    "hand": "Hand",
    "elbow": "Elbow",
    "shoulder": "Shoulder",
    "hip": "Hip",
    "leg": "Leg",
}
TARGET_PER_CLASS = int(os.environ.get("BALANCE_TARGET_PER_PART", "1200"))
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".jfif", ".bmp")


def _is_image(path):
    return path.lower().endswith(IMAGE_EXTENSIONS)


def _resolve_body_part(row, columns):
    for col in BODY_COLUMNS:
        if col in columns and int(row.get(col, 0) or 0) == 1:
            return BODY_LABELS[col]
    return None


def load_fracatlas_df():
    if not os.path.exists(CSV_PATH):
        return pd.DataFrame()
    df = pd.read_csv(CSV_PATH)
    records = []
    for _, row in df.iterrows():
        folder = "Fractured" if int(row.get("fractured", 0)) == 1 else "Non_fractured"
        path = os.path.join(FRACATLAS_IMAGES_DIR, folder, str(row["image_id"]))
        if not os.path.exists(path):
            continue
        part = _resolve_body_part(row, df.columns)
        if part is None:
            continue
        label = "fractured" if int(row.get("fractured", 0)) == 1 else "normal"
        records.append({
            "Filepath": path,
            "Label": label,
            "Part": part,
            "Source": "fracatlas",
        })
    return pd.DataFrame(records)


def load_mura_df(body_root):
    records = []
    if not os.path.isdir(body_root):
        return pd.DataFrame()
    for part in os.listdir(body_root):
        if part not in BODY_LABELS.values():
            continue
        part_path = os.path.join(body_root, part)
        if not os.path.isdir(part_path):
            continue
        for patient in os.listdir(part_path):
            patient_path = os.path.join(part_path, patient)
            if not os.path.isdir(patient_path):
                continue
            for status in os.listdir(patient_path):
                status_lower = status.lower()
                if "positive" in status_lower or "fractur" in status_lower:
                    label = "fractured"
                else:
                    label = "normal"
                status_path = os.path.join(patient_path, status)
                if not os.path.isdir(status_path):
                    continue
                for img in os.listdir(status_path):
                    if not _is_image(img):
                        continue
                    records.append({
                        "Filepath": os.path.join(status_path, img),
                        "Label": label,
                        "Part": part,
                        "Source": "mura",
                        "Patient": f"{part}_{patient}",
                    })
    return pd.DataFrame(records)


def balance_parts(df, target=TARGET_PER_CLASS):
    """Cap each body part at target samples, stratified by fractured/normal."""
    frames = []
    for part, group in df.groupby("Part"):
        if len(group) <= target:
            frames.append(group)
            print(f"  {part}: {len(group)} (kept all)")
            continue
        frac_df = group[group["Label"] == "fractured"]
        norm_df = group[group["Label"] == "normal"]
        n_frac = min(len(frac_df), max(1, target // 3))
        n_norm = min(len(norm_df), target - n_frac)
        sampled = pd.concat([
            frac_df.sample(n_frac, random_state=42) if n_frac else frac_df.iloc[0:0],
            norm_df.sample(n_norm, random_state=42) if n_norm else norm_df.iloc[0:0],
        ])
        frames.append(sampled)
        print(f"  {part}: {len(group)} -> {len(sampled)} (frac={n_frac}, norm={n_norm})")
    return pd.concat(frames, ignore_index=True)


def patient_level_split(df, train_size=0.8, random_state=42):
    if "Patient" not in df.columns or df["Patient"].nunique() < 4:
        stratify = df["Label"] if df["Label"].value_counts().min() > 1 else None
        return train_test_split(
            df, train_size=train_size, random_state=random_state, stratify=stratify
        )

    patients = df["Patient"].unique()
    rng = np.random.default_rng(random_state)
    rng.shuffle(patients)
    split = max(1, int(len(patients) * train_size))
    if split >= len(patients):
        split = len(patients) - 1
    train_patients = set(patients[:split])
    train_df = df[df["Patient"].isin(train_patients)]
    val_df = df[~df["Patient"].isin(train_patients)]
    if val_df.empty:
        return train_test_split(df, train_size=train_size, random_state=random_state)
    print(f"  Patient split: {len(train_patients)} train / {len(patients) - len(train_patients)} val patients")
    return train_df, val_df


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)

    body_root = os.path.join(OLD_DATASET_DIR, "train_valid")
    if not os.path.isdir(body_root):
        body_root = OLD_DATASET_DIR

    print("Loading MURA...")
    mura_df = load_mura_df(body_root)
    print(f"  MURA: {len(mura_df)} images")

    print("Loading FracAtlas...")
    frac_df = load_fracatlas_df()
    print(f"  FracAtlas: {len(frac_df)} images")

    combined = pd.concat([mura_df, frac_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["Filepath"], keep="first")
    print(f"\nCombined (deduped): {len(combined)} images")

    print("\nPer-part distribution BEFORE balancing:")
    print(combined.groupby(["Part", "Label"]).size().unstack(fill_value=0).to_string())

    print("\nBalancing...")
    balanced = balance_parts(combined)

    print("\nPer-part distribution AFTER balancing:")
    print(balanced.groupby(["Part", "Label"]).size().unstack(fill_value=0).to_string())

    manifest_path = os.path.join(REPORT_DIR, "balanced_manifest.csv")
    balanced.to_csv(manifest_path, index=False)
    print(f"\nFracture manifest: {manifest_path}")

    parts_manifest = balanced[["Filepath", "Part"]].rename(columns={"Part": "Label"})
    parts_manifest = parts_manifest.drop_duplicates(subset=["Filepath"])
    parts_path = os.path.join(REPORT_DIR, "body_parts_manifest.csv")
    parts_manifest.to_csv(parts_path, index=False)
    print(f"Body-parts manifest: {parts_path}")

    for part, group in balanced.groupby("Part"):
        train_df, val_df = patient_level_split(group)
        train_path = os.path.join(REPORT_DIR, f"{part}_train.csv")
        val_path = os.path.join(REPORT_DIR, f"{part}_val.csv")
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        print(f"  {part}: {len(train_df)} train / {len(val_df)} val")

    print("\nData balancing complete.")


if __name__ == "__main__":
    main()
