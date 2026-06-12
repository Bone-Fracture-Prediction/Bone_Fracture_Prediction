import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from PIL import Image

MAX_VALIDATION_WORKERS = min(16, (os.cpu_count() or 4) + 2)


def validate_image_file(path):
    if not path or not os.path.isfile(path):
        return False
    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            rgb.load()
        return True
    except Exception:
        return False


def filter_valid_images(df, filepath_column="Filepath", show_warnings=True, max_warnings=100):
    if df.empty:
        return df.copy(), []

    paths = df[filepath_column].astype(str).tolist()
    rows = list(df.itertuples(index=False, name=None))
    columns = list(df.columns)
    path_index = columns.index(filepath_column)

    valid_rows = []
    skipped = []

    def _check(path):
        return path, validate_image_file(path)

    with ThreadPoolExecutor(max_workers=MAX_VALIDATION_WORKERS) as executor:
        results = executor.map(_check, paths)

    for row_values, (path, is_valid) in zip(rows, results):
        if is_valid:
            valid_rows.append(dict(zip(columns, row_values)))
            continue

        skipped.append(path)
        if show_warnings and len(skipped) <= max_warnings:
            print(f"WARNING: Skipping corrupt image: {path}")
        elif show_warnings and len(skipped) == max_warnings + 1:
            print("WARNING: ... suppressing further corrupt image warnings ...")

    if valid_rows:
        valid_df = pd.DataFrame(valid_rows).reset_index(drop=True)
    else:
        valid_df = df.iloc[0:0].copy()

    return valid_df, skipped


def print_dataset_summary(title, total_found, valid_df, skipped_paths, label_column="Label"):
    print(f"\n--- {title} ---")
    print(f"Total images: {total_found}")
    print(f"Valid images: {len(valid_df)}")
    print(f"Skipped corrupt images: {len(skipped_paths)}")

    if valid_df.empty or label_column not in valid_df.columns:
        return

    print("Class distribution:")
    for label, count in valid_df[label_column].value_counts().sort_index().items():
        print(f"  {label}: {count}")
