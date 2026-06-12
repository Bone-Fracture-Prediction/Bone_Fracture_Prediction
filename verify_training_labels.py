"""
Verify all fracture training labels before a long training run.

Run: .venv310\\Scripts\\python verify_training_labels.py
"""

import pandas as pd

from training_fracture import (
    FRACTURE_LABELS,
    _old_dataset_body_root,
    categories_parts,
    get_frac_part_data,
    get_old_part_data,
    load_extra_datasets,
    _filter_images,
)
from training_labels import audit_old_dataset_folders, verify_and_filter_labels


def main():
    print("=" * 60)
    print("FRACTURE TRAINING LABEL VERIFICATION")
    print("=" * 60)
    print(f"Label order for model output: {FRACTURE_LABELS}")
    print("  index 0 = fractured")
    print("  index 1 = normal")
    audit_old_dataset_folders(_old_dataset_body_root())

    for part in categories_parts:
        print(f"\n{'=' * 40}\nBody part: {part}\n{'=' * 40}")
        old_df = get_old_part_data(part)
        frac_df = get_frac_part_data(part)
        extra_df = load_extra_datasets(part)
        images = _filter_images(pd.concat([old_df, frac_df, extra_df], ignore_index=True))
        print(f"Sources: old={len(old_df)} fracatlas={len(frac_df)} extra={len(extra_df)}")
        verify_and_filter_labels(images, strict=True, verbose=True)


if __name__ == "__main__":
    main()
