import hashlib
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import mixed_precision
from tensorflow.keras.layers import BatchNormalization

from training_common import (
    AUTOTUNE,
    binary_fracture_metrics,
    fracture_augmentation_model,
    fracture_callbacks,
    preprocess_for,
)
from training_data import filter_valid_images, print_dataset_summary
from training_labels import audit_old_dataset_folders, verify_and_filter_labels


# --- Training configuration ---
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
BACKBONE = "efficientnetb0"
MAX_SAMPLES = None  # use full dataset; set int to cap for smoke tests
BATCH_SIZE_OOM_FALLBACK = 16
FOCAL_GAMMA = 2.5
LABEL_SMOOTHING = 0.10

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".jfif", ".bmp")

# Uncomment to add heavier backbones for accuracy runs:
# OPTIONAL_ARCHITECTURES = ["DenseNet201", "EfficientNetB4", "ConvNeXtTiny"]


def _canonical_architecture(name):
    key = name.strip().lower().replace("_", "").replace("-", "")
    mapping = {
        "efficientnetb0": "EfficientNetB0",
        "efficientnetb4": "EfficientNetB4",
        "densenet201": "DenseNet201",
        "convnexttiny": "ConvNeXtTiny",
    }
    if key not in mapping:
        raise ValueError(f"Unknown backbone: {name}")
    return mapping[key]


ARCHITECTURES = [_canonical_architecture(BACKBONE)]
FRACTURE_LABELS = ["fractured", "normal"]

gpus = tf.config.experimental.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

tf.config.optimizer.set_jit(True)
mixed_precision.set_global_policy("mixed_float16")
strategy = tf.distribute.MirroredStrategy()

# --- 1. PATHS ---
THIS_FOLDER = os.path.dirname(os.path.abspath(__file__))
OLD_DATASET_DIR = os.path.join(THIS_FOLDER, "Dataset")
FRACATLAS_DIR = "D:/MINOR PROJECT 2/Datasets/FracAtlas"
CSV_PATH = os.path.join(FRACATLAS_DIR, "dataset.csv")
FRACATLAS_IMAGES_DIR = os.path.join(FRACATLAS_DIR, "images")

BONE_AUG_COMMINUTED = r"D:\MINOR PROJECT 2\Datasets\Bone Fracture\Augmented\Comminuted Bone Fracture"

BONE_AUG_SIMPLE = r"D:\MINOR PROJECT 2\Datasets\Bone Fracture\Augmented\Simple Bone Fracture"

# Removed: Bone_Fracture_Binary_Classification, Bone Fracture Original (Comminuted/Simple) — noisy / biased.
CACHE_DIR = os.path.join(THIS_FOLDER, "cache", "tfdata")
categories_parts = ["Elbow", "Hand", "Hip", "Leg", "Shoulder"]


def _empty_frame():
    return pd.DataFrame(columns=["Filepath", "Label"])


def _is_image(path):
    return path.lower().endswith(IMAGE_EXTENSIONS)


def _old_dataset_body_root():
    train_valid = os.path.join(OLD_DATASET_DIR, "train_valid")
    return train_valid if os.path.isdir(train_valid) else OLD_DATASET_DIR


# --- 2. LOAD OLD DATASET (Fracture Logic) ---
def get_old_part_data(target_part):
    data = []
    body_path = os.path.join(_old_dataset_body_root(), target_part)
    if not os.path.isdir(body_path):
        return _empty_frame()

    for patient_id in os.listdir(body_path):
        patient_path = os.path.join(body_path, patient_id)
        if not os.path.isdir(patient_path):
            continue
        for status in os.listdir(patient_path):
            status_lower = status.lower()
            if "positive" in status_lower or "fracture" in status_lower:
                label = "fractured"
            elif "negative" in status_lower or "normal" in status_lower or "healthy" in status_lower:
                label = "normal"
            else:
                print(f"WARNING: Unknown status folder '{status}' -> defaulting to normal")
                label = "normal"
            status_path = os.path.join(patient_path, status)
            if not os.path.isdir(status_path):
                continue
            for img in os.listdir(status_path):
                full_path = os.path.join(status_path, img)
                if _is_image(full_path):
                    data.append({"Filepath": full_path, "Label": label})
    return pd.DataFrame(data)


# --- 3. LOAD FRACATLAS DATASET (Fracture Logic) ---
def get_frac_part_data(target_part):
    if not os.path.exists(CSV_PATH):
        print(f"FracAtlas CSV not found, skipping: {CSV_PATH}")
        return _empty_frame()

    df = pd.read_csv(CSV_PATH)
    part_col = target_part.lower()

    if part_col not in df.columns:
        return _empty_frame()

    part_df = df[df[part_col] == 1].copy()

    def get_full_path(row):
        is_fractured = int(row["fractured"]) == 1
        folder = "Fractured" if is_fractured else "Non_fractured"
        return os.path.join(FRACATLAS_IMAGES_DIR, folder, row["image_id"])

    part_df["Filepath"] = part_df.apply(get_full_path, axis=1)
    # fractured=1 -> label fractured (class index 0); fractured=0 -> normal (class index 1)
    part_df["Label"] = part_df["fractured"].apply(lambda x: "fractured" if int(x) == 1 else "normal")
    part_df = part_df[part_df["Filepath"].map(os.path.exists)]

    return part_df[["Filepath", "Label"]]


def load_extra_datasets(part):
    part = part.lower()
    data = []

    fractured_paths = [
        BONE_AUG_COMMINUTED,
        BONE_AUG_SIMPLE,
    ]

    normal_paths = []

    for folder in fractured_paths:
        if not os.path.isdir(folder):
            print(f"Extra fractured dataset not found, skipping: {folder}")
            continue
        for img in os.listdir(folder):
            full = os.path.join(folder, img)
            name = img.lower()
            if _is_image(full) and part in name:
                data.append({"Filepath": full, "Label": "fractured"})

    for folder in normal_paths:
        if not os.path.isdir(folder):
            print(f"Extra normal dataset not found, skipping: {folder}")
            continue
        for img in os.listdir(folder):
            full = os.path.join(folder, img)
            name = img.lower()
            if _is_image(full) and part in name:
                data.append({"Filepath": full, "Label": "normal"})

    return pd.DataFrame(data)


def _filter_images(df):
    if df.empty:
        return df
    df = df[df["Label"].isin(FRACTURE_LABELS)].copy()
    df = df[df["Filepath"].map(os.path.exists)]
    return df.reset_index(drop=True)


def _safe_split(df, train_size, random_state):
    stratify = df["Label"] if df["Label"].value_counts().min() > 1 else None
    return train_test_split(
        df,
        train_size=train_size,
        shuffle=True,
        random_state=random_state,
        stratify=stratify
    )


def _application_for(architecture):
    applications = {
        "DenseNet201": tf.keras.applications.DenseNet201,
        "EfficientNetB0": tf.keras.applications.EfficientNetB0,
        "EfficientNetB4": tf.keras.applications.EfficientNetB4,
    }
    if architecture == "ConvNeXtTiny":
        if not hasattr(tf.keras.applications, "ConvNeXtTiny"):
            raise RuntimeError("ConvNeXtTiny requires a newer TensorFlow/Keras version.")
        return tf.keras.applications.ConvNeXtTiny
    return applications[architecture]


def _steps_per_epoch(sample_count, batch_size):
    return max(1, int(np.ceil(sample_count / batch_size)))


def _print_training_speed_summary(
    task_name,
    total_images,
    train_samples,
    val_samples,
    batch_size,
    architectures=None,
):
    architectures = architectures or ARCHITECTURES
    steps = _steps_per_epoch(train_samples, batch_size)
    total_opt_steps = steps * EPOCHS
    print("\n--- Training speed summary (before fit) ---")
    print(f"Task: {task_name}")
    print(f"Total images (this run): {total_images}")
    print(f"Train images: {train_samples}")
    print(f"Validation images: {val_samples}")
    print(f"Batch size: {batch_size}")
    print(f"Estimated steps per epoch: {steps}")
    for architecture in architectures:
        print(f"Estimated total optimization steps ({architecture}): {total_opt_steps}")

    print("\n--- Training configuration ---")
    print(f"IMG_SIZE: {IMG_SIZE}")
    print(f"EPOCHS: {EPOCHS}")
    print(f"BACKBONE: {BACKBONE}")
    print(f"Architectures: {list(architectures)}")
    print(f"Learning rate: {LEARNING_RATE}")


def _cache_name(part, split_name, architecture, filepaths):
    joined = "|".join(filepaths)
    digest = hashlib.sha1(joined.encode("utf-8")).hexdigest()[:12]
    return os.path.join(CACHE_DIR, f"fracture_{part}_{split_name}_{architecture}_{digest}")


def _class_weights(train_df, label_to_index):
    encoded = train_df["Label"].map(label_to_index).astype("int32").to_numpy()
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array(sorted(label_to_index.values())),
        y=encoded
    )
    return {index: float(weight) for index, weight in zip(sorted(label_to_index.values()), weights)}


def _make_dataset(df, label_to_index, architecture, part, split_name, class_weights=None, training=False, batch_size=None):
    if batch_size is None:
        batch_size = BATCH_SIZE
    preprocess_input = preprocess_for(architecture)
    paths = df["Filepath"].astype(str).tolist()
    labels = df["Label"].map(label_to_index).astype("int32").tolist()
    weights = [class_weights.get(label, 1.0) if class_weights else 1.0 for label in labels]
    os.makedirs(CACHE_DIR, exist_ok=True)

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels, weights))

    def _load_image_py(path_bytes, label, weight):
        path = path_bytes.numpy().decode("utf-8")
        try:
            from PIL import Image
            with Image.open(path) as img:
                img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
                array = np.asarray(img, dtype=np.float32)
        except Exception:
            array = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        return array, label.numpy(), weight.numpy()

    def load_image(path, label, weight):
        image, label_i, weight_f = tf.py_function(
            _load_image_py,
            [path, label, weight],
            [tf.float32, tf.int32, tf.float32],
        )
        image.set_shape([IMG_SIZE, IMG_SIZE, 3])
        label_i.set_shape([])
        weight_f.set_shape([])
        label_oh = tf.one_hot(label_i, len(label_to_index))
        return image, label_oh, weight_f

    dataset = dataset.map(load_image, num_parallel_calls=AUTOTUNE)
    dataset = dataset.filter(
        lambda image, _label, _weight: tf.reduce_sum(image) > 0.0
    )
    dataset = dataset.cache(_cache_name(part, split_name, architecture, paths))

    if training:
        augmentation = fracture_augmentation_model()

        def augment(image, label, weight):
            image = augmentation(image, training=True)
            image = preprocess_input(image)
            return image, label, weight

        dataset = dataset.shuffle(min(len(df), 2048), reshuffle_each_iteration=True)
        dataset = dataset.map(augment, num_parallel_calls=AUTOTUNE)
    else:
        def preprocess(image, label, weight):
            return preprocess_input(image), label, weight

        dataset = dataset.map(preprocess, num_parallel_calls=AUTOTUNE)

    return dataset.batch(batch_size).prefetch(AUTOTUNE)


def _build_model(architecture):
    application = _application_for(architecture)
    pretrained_model = application(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    pretrained_model.trainable = True
    for layer in pretrained_model.layers[:-60]:
        layer.trainable = False

    x = pretrained_model.output
    channels = x.shape[-1]
    se = tf.keras.layers.Dense(
        max(1, channels // 16),
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
    )(x)
    se = tf.keras.layers.Dense(channels, activation="sigmoid")(se)
    x = tf.keras.layers.Multiply()([x, se])

    x = tf.keras.layers.Dense(512, kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = BatchNormalization()(x)
    x = tf.keras.layers.Activation("gelu")(x)
    x = tf.keras.layers.Dropout(0.45)(x)

    x = tf.keras.layers.Dense(256, kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = BatchNormalization()(x)
    x = tf.keras.layers.Activation("gelu")(x)
    x = tf.keras.layers.Dropout(0.35)(x)

    outputs = tf.keras.layers.Dense(2, activation="softmax", dtype="float32")(x)
    return tf.keras.Model(pretrained_model.input, outputs)


def _load_balanced_fracture_data(part):
    balance_dir = os.path.join(THIS_FOLDER, "reports", "data_balance")
    frames = []
    for name in (f"{part}_train.csv", f"{part}_val.csv"):
        path = os.path.join(balance_dir, name)
        if not os.path.exists(path):
            continue
        chunk = pd.read_csv(path)
        if "Filepath" in chunk.columns and "Label" in chunk.columns:
            frames.append(chunk[["Filepath", "Label"]])
    if not frames:
        return None
    merged = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["Filepath"])
    return _filter_images(merged)


# --- 4. MASTER TRAINING LOOP ---
def train_part_model(part, architecture):
    print(f"\n{'=' * 40}")
    print(f"------- Training {architecture} {part} Fracture Model -------")
    print(f"{'=' * 40}")

    old_df = get_old_part_data(part)
    frac_df = get_frac_part_data(part)
    extra_df = load_extra_datasets(part)
    balanced_df = _load_balanced_fracture_data(part)

    frames = [old_df, frac_df, extra_df]
    if balanced_df is not None and not balanced_df.empty:
        print(f"  + balanced manifest: {len(balanced_df)} images for {part}")
        frames.append(balanced_df)

    images = _filter_images(pd.concat(frames, ignore_index=True).drop_duplicates(subset=["Filepath"]))

    if images.empty:
        print(f"No images found for {part}. Skipping.")
        return

    total_found = len(images)
    images, skipped = filter_valid_images(images)
    print_dataset_summary(f"{part} fracture dataset (raw)", total_found, images, skipped)

    images, label_audit = verify_and_filter_labels(images, strict=True, verbose=True)
    if label_audit["removed"] > 0:
        print(f"WARNING: Removed {label_audit['removed']} mislabeled or ambiguous paths.")

    if images.empty:
        print(f"No images remain for {part} after label verification. Skipping.")
        return

    if images.empty:
        print(f"No valid images found for {part} after filtering corrupt files. Skipping.")
        return
    if images["Label"].nunique() < 2:
        print(f"Only one class found for {part}. Skipping.")
        return

    if MAX_SAMPLES is not None and len(images) > MAX_SAMPLES:
        images = images.sample(MAX_SAMPLES, random_state=42).reset_index(drop=True)

    total_images = len(images)
    images = images.sample(frac=1, random_state=1).reset_index(drop=True)

    label_to_index = {label: index for index, label in enumerate(FRACTURE_LABELS)}
    train_df, test_df = _safe_split(images, train_size=0.9, random_state=1)
    train_df, val_df = _safe_split(train_df, train_size=0.8, random_state=2)
    class_weights = _class_weights(train_df, label_to_index)

    batch_candidates = [BATCH_SIZE]
    if BATCH_SIZE > BATCH_SIZE_OOM_FALLBACK:
        batch_candidates.append(BATCH_SIZE_OOM_FALLBACK)

    os.makedirs(os.path.join(THIS_FOLDER, "weights"), exist_ok=True)
    history = None

    for batch_try in batch_candidates:
        _print_training_speed_summary(
            f"{architecture} {part} fracture classification",
            total_images=total_images,
            train_samples=len(train_df),
            val_samples=len(val_df),
            batch_size=batch_try,
            architectures=[architecture],
        )

        train_ds = _make_dataset(
            train_df,
            label_to_index,
            architecture,
            part,
            "train",
            class_weights=class_weights,
            training=True,
            batch_size=batch_try,
        )
        val_ds = _make_dataset(
            val_df, label_to_index, architecture, part, "val", training=False, batch_size=batch_try
        )
        test_ds = _make_dataset(
            test_df, label_to_index, architecture, part, "test", training=False, batch_size=batch_try
        )

        print(f"Building {architecture} {part} fracture model (batch_size={batch_try})...")
        try:
            tf.keras.backend.clear_session()
            steps_per_epoch = _steps_per_epoch(len(train_df), batch_try)
            total_steps = EPOCHS * steps_per_epoch
            lr_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(
                initial_learning_rate=LEARNING_RATE,
                first_decay_steps=max(1, total_steps // 3),
                t_mul=1.5,
                m_mul=0.85,
                alpha=1e-6,
            )
            with strategy.scope():
                model = _build_model(architecture)
                model.compile(
                    optimizer=tf.keras.optimizers.AdamW(
                        learning_rate=lr_schedule,
                        weight_decay=WEIGHT_DECAY,
                    ),
                    loss=tf.keras.losses.CategoricalFocalCrossentropy(
                        gamma=FOCAL_GAMMA,
                        label_smoothing=LABEL_SMOOTHING,
                    ),
                    metrics=binary_fracture_metrics(),
                )

            weights_dir = os.path.join(THIS_FOLDER, "weights")
            history = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=EPOCHS,
                callbacks=fracture_callbacks(
                    architecture, part, weights_dir, val_ds, fractured_index=0
                ),
            )
            break
        except tf.errors.ResourceExhaustedError:
            print(
                f"Resource exhausted (GPU OOM) at batch_size={batch_try}. "
                f"{'Retrying with batch_size=' + str(BATCH_SIZE_OOM_FALLBACK) + '...' if batch_try != BATCH_SIZE_OOM_FALLBACK else 'Cannot reduce further.'}"
            )
            if batch_try == batch_candidates[-1]:
                raise

    model_path = os.path.join(THIS_FOLDER, "weights", f"{architecture}_{part}_frac.keras")
    model.save(model_path)

    labels_path = os.path.join(THIS_FOLDER, "weights", f"{architecture}_{part}_frac_labels.json")
    with open(labels_path, "w", encoding="utf-8") as labels_file:
        json.dump(FRACTURE_LABELS, labels_file, indent=2)

    results = model.evaluate(test_ds, verbose=0)
    print(dict(zip(model.metrics_names, results)))

    try:
        from training_metrics import collect_fracture_probs, evaluate_binary_predictions, print_binary_metrics
        from inference_config import FRACTURE_THRESHOLD_HIGH

        y_true, y_prob = collect_fracture_probs(model, test_ds, fractured_index=0)
        y_true_binary = (y_true == 0).astype(int)
        test_metrics = evaluate_binary_predictions(
            y_true_binary, y_prob, threshold=FRACTURE_THRESHOLD_HIGH
        )
        print_binary_metrics(test_metrics, title=f"{part} held-out test (threshold={FRACTURE_THRESHOLD_HIGH})")
    except Exception as exc:
        print(f"Extended test metrics skipped: {exc}")

    print(f"{architecture} {part} fracture model saved successfully: {model_path}")
    try:
        from predictions import clear_model_cache
        clear_model_cache()
    except Exception:
        pass
    return history


if __name__ == "__main__":
    import sys

    print("\n--- Fracture training run ---")
    audit_old_dataset_folders(_old_dataset_body_root())
    print(f"BACKBONE: {BACKBONE}")
    print(f"Architectures: {ARCHITECTURES}")

    only_parts = [p.strip() for p in sys.argv[1:]] if len(sys.argv) > 1 else categories_parts
    print(f"Body parts: {only_parts}")

    for category in only_parts:
        for model_architecture in ARCHITECTURES:
            try:
                train_part_model(category, model_architecture)
            except Exception as exc:
                print(f"Skipping {model_architecture} {category}: {exc}")

    print("\nFracture training run complete.")
