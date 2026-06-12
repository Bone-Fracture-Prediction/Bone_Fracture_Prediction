import hashlib
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import mixed_precision
from tensorflow.keras.layers import BatchNormalization

from training_common import AUTOTUNE, body_part_callbacks, conservative_augmentation_model, preprocess_for
from training_data import filter_valid_images, print_dataset_summary


# --- Training configuration ---
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15
BACKBONE = "efficientnetb0"
MAX_SAMPLES = None
BATCH_SIZE_OOM_FALLBACK = 16
LABEL_SMOOTHING = 0.05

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
CACHE_DIR = os.path.join(THIS_FOLDER, "cache", "tfdata")

# Combined categories. Training uses the subset that exists in the data.
Labels = ["Elbow", "Hand", "Hip", "Leg", "Shoulder"]


def _empty_frame():
    return pd.DataFrame(columns=["Filepath", "Label"])


def _is_image(path):
    return path.lower().endswith(IMAGE_EXTENSIONS)


def _old_dataset_body_root():
    train_valid = os.path.join(OLD_DATASET_DIR, "train_valid")
    return train_valid if os.path.isdir(train_valid) else OLD_DATASET_DIR


# --- 2. LOAD OLD DATASET ---
def load_old_dataset():
    data = []
    body_root = _old_dataset_body_root()
    if not os.path.isdir(body_root):
        print(f"Old dataset not found: {body_root}")
        return _empty_frame()

    for body in os.listdir(body_root):
        if body not in Labels:
            continue
        body_path = os.path.join(body_root, body)
        if not os.path.isdir(body_path):
            continue
        for patient_id in os.listdir(body_path):
            patient_path = os.path.join(body_path, patient_id)
            if not os.path.isdir(patient_path):
                continue
            for status in os.listdir(patient_path):
                status_path = os.path.join(patient_path, status)
                if not os.path.isdir(status_path):
                    continue
                for img in os.listdir(status_path):
                    full_path = os.path.join(status_path, img)
                    if _is_image(full_path):
                        data.append({"Filepath": full_path, "Label": body})
    return pd.DataFrame(data)


# FracAtlas body-tag priority: finer regions before coarse (reduces forearm→Leg drops).
FRACATLAS_BODY_COLUMNS = ["hand", "elbow", "shoulder", "hip", "leg"]
FRACATLAS_BODY_LABELS = {
    "hand": "Hand",
    "elbow": "Elbow",
    "shoulder": "Shoulder",
    "hip": "Hip",
    "leg": "Leg",
}


def audit_fracatlas_body_tags():
    """Print FracAtlas body-tag stats before training (catches Arm→Leg mapping issues)."""
    if not os.path.exists(CSV_PATH):
        print(f"FracAtlas CSV not found: {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)
    print("\n--- FracAtlas body tag audit ---")
    tag_cols = [c for c in FRACATLAS_BODY_COLUMNS if c in df.columns]
    for col in tag_cols:
        print(f"  {col}: {int(df[col].sum())} images")

    if tag_cols:
        tag_sum = df[tag_cols].sum(axis=1)
        untagged = int((tag_sum == 0).sum())
        multi = int((tag_sum > 1).sum())
        print(f"  Untagged (excluded): {untagged}")
        print(f"  Multi-tag rows (priority mapping): {multi}")
        if "hand" in df.columns and "leg" in df.columns:
            hand_leg = int(((df["hand"] == 1) & (df["leg"] == 1)).sum())
            print(f"  hand+leg overlap (Arm->Leg confusion source): {hand_leg}")
        if multi:
            print("  Multi-tag sample counts:")
            for col in tag_cols:
                both = int(((tag_sum > 1) & (df[col] == 1)).sum())
                if both:
                    print(f"    includes {col}: {both}")


def _fracatlas_body_part(row):
    for col in FRACATLAS_BODY_COLUMNS:
        if col in row.index and int(row.get(col, 0) or 0) == 1:
            return FRACATLAS_BODY_LABELS[col]
    return "Mixed"


# --- 3. LOAD FRACATLAS DATASET ---
def load_fracatlas_dataset():
    if not os.path.exists(CSV_PATH):
        print(f"FracAtlas CSV not found, skipping: {CSV_PATH}")
        return _empty_frame()

    df = pd.read_csv(CSV_PATH)
    records = []
    multi_tag_count = 0

    for _, row in df.iterrows():
        folder = "Fractured" if int(row.get("fractured", 0)) == 1 else "Non_fractured"
        path = os.path.join(FRACATLAS_IMAGES_DIR, folder, str(row["image_id"]))
        if not os.path.exists(path):
            continue
        tags_found = [
            col for col in FRACATLAS_BODY_COLUMNS
            if col in df.columns and int(row.get(col, 0) or 0) == 1
        ]
        part = _fracatlas_body_part(row)
        if part == "Mixed":
            continue
        if len(tags_found) > 1:
            multi_tag_count += 1
        records.append({"Filepath": path, "Label": part})

    result = pd.DataFrame(records)
    print(f"FracAtlas body-parts: {len(result)} images, {multi_tag_count} multi-tag rows resolved")
    return result


def _filter_images(df):
    if df.empty:
        return df
    df = df[df["Label"].isin(Labels)].copy()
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




def _cache_name(split_name, architecture, filepaths):
    joined = "|".join(filepaths)
    digest = hashlib.sha1(joined.encode("utf-8")).hexdigest()[:12]
    return os.path.join(CACHE_DIR, f"body_{split_name}_{architecture}_{digest}")


def _make_dataset(df, label_to_index, architecture, split_name, training=False, batch_size=None):
    if batch_size is None:
        batch_size = BATCH_SIZE
    preprocess_input = preprocess_for(architecture)
    paths = df["Filepath"].astype(str).tolist()
    labels = df["Label"].map(label_to_index).astype("int32").tolist()
    os.makedirs(CACHE_DIR, exist_ok=True)

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load_image(path, label):
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
        image = tf.cast(image, tf.float32)
        label = tf.one_hot(label, len(label_to_index))
        return image, label

    dataset = dataset.map(load_image, num_parallel_calls=AUTOTUNE)
    dataset = dataset.cache(_cache_name(split_name, architecture, paths))

    if training:
        augmentation = conservative_augmentation_model()

        def augment(image, label):
            image = augmentation(image, training=True)
            image = preprocess_input(image)
            return image, label

        dataset = dataset.shuffle(min(len(df), 2048), reshuffle_each_iteration=True)
        dataset = dataset.map(augment, num_parallel_calls=AUTOTUNE)
    else:
        def preprocess(image, label):
            return preprocess_input(image), label

        dataset = dataset.map(preprocess, num_parallel_calls=AUTOTUNE)

    return dataset.batch(batch_size).prefetch(AUTOTUNE)


def _build_model(architecture, class_count):
    application = _application_for(architecture)
    pretrained_model = application(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
        pooling="avg"
    )
    pretrained_model.trainable = True

    for layer in pretrained_model.layers[:-50]:
        layer.trainable = False

    inputs = pretrained_model.input
    x = tf.keras.layers.Dense(512)(pretrained_model.output)
    x = BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.Dropout(0.4)(x)

    x = tf.keras.layers.Dense(256)(x)
    x = BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    x = tf.keras.layers.Dense(128)(x)
    x = BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    outputs = tf.keras.layers.Dense(
        class_count,
        activation="softmax",
        dtype="float32"
    )(x)
    return tf.keras.Model(inputs, outputs)


def _metrics(class_count):
    metrics = [
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
    ]
    if class_count > 2:
        metrics.append(tf.keras.metrics.AUC(name="auc", multi_label=True, num_labels=class_count))
    else:
        metrics.append(tf.keras.metrics.AUC(name="auc"))
    return metrics


def train_body_part_model(architecture, images):
    available_labels = [label for label in Labels if label in set(images["Label"])]
    if len(available_labels) < 2:
        print(f"Skipping {architecture}: need at least two body-part classes.")
        return

    total_images = len(images)
    label_to_index = {label: index for index, label in enumerate(available_labels)}
    train_df, test_df = _safe_split(images, train_size=0.9, random_state=1)
    train_df, val_df = _safe_split(train_df, train_size=0.8, random_state=2)

    batch_candidates = [BATCH_SIZE]
    if BATCH_SIZE > BATCH_SIZE_OOM_FALLBACK:
        batch_candidates.append(BATCH_SIZE_OOM_FALLBACK)

    os.makedirs(os.path.join(THIS_FOLDER, "weights"), exist_ok=True)
    history = None

    for batch_try in batch_candidates:
        _print_training_speed_summary(
            f"{architecture} body-part classification",
            total_images=total_images,
            train_samples=len(train_df),
            val_samples=len(val_df),
            batch_size=batch_try,
            architectures=[architecture],
        )

        train_ds = _make_dataset(
            train_df, label_to_index, architecture, "train", training=True, batch_size=batch_try
        )
        val_ds = _make_dataset(
            val_df, label_to_index, architecture, "val", training=False, batch_size=batch_try
        )
        test_ds = _make_dataset(
            test_df, label_to_index, architecture, "test", training=False, batch_size=batch_try
        )

        print(f"Building {architecture} Body Parts Model (batch_size={batch_try})...")
        try:
            tf.keras.backend.clear_session()
            with strategy.scope():
                model = _build_model(architecture, len(available_labels))
                model.compile(
                    optimizer=tf.keras.optimizers.AdamW(
                        learning_rate=LEARNING_RATE,
                        weight_decay=WEIGHT_DECAY
                    ),
                    loss=tf.keras.losses.CategoricalFocalCrossentropy(label_smoothing=LABEL_SMOOTHING),
                    metrics=_metrics(len(available_labels))
                )

            weights_dir = os.path.join(THIS_FOLDER, "weights")
            history = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=EPOCHS,
                callbacks=body_part_callbacks(architecture, weights_dir),
            )
            break
        except tf.errors.ResourceExhaustedError:
            print(
                f"Resource exhausted (GPU OOM) at batch_size={batch_try}. "
                f"{'Retrying with batch_size=' + str(BATCH_SIZE_OOM_FALLBACK) + '...' if batch_try != BATCH_SIZE_OOM_FALLBACK else 'Cannot reduce further.'}"
            )
            if batch_try == batch_candidates[-1]:
                raise

    model_path = os.path.join(THIS_FOLDER, "weights", f"{architecture}_BodyParts.keras")
    model.save(model_path)

    labels_path = os.path.join(THIS_FOLDER, "weights", f"{architecture}_BodyParts_labels.json")
    with open(labels_path, "w", encoding="utf-8") as labels_file:
        json.dump(available_labels, labels_file, indent=2)

    results = model.evaluate(test_ds, verbose=0)
    print(dict(zip(model.metrics_names, results)))
    print(f"{architecture} body-part model saved successfully: {model_path}")
    try:
        from predictions import clear_model_cache
        clear_model_cache()
    except Exception:
        pass
    return history


def _prepare_body_part_dataset():
    print("Merging datasets...")
    old_df = load_old_dataset()
    frac_df = load_fracatlas_dataset()
    images = _filter_images(pd.concat([old_df, frac_df], ignore_index=True))

    if images.empty:
        raise RuntimeError("No body-part training images found.")

    total_found = len(images)
    images, skipped = filter_valid_images(images)

    print_dataset_summary("Body-part dataset", total_found, images, skipped)

    if images.empty:
        raise RuntimeError("No valid body-part training images found after filtering corrupt files.")

    if MAX_SAMPLES is not None and len(images) > MAX_SAMPLES:
        images = images.sample(MAX_SAMPLES, random_state=42).reset_index(drop=True)
    return images.sample(frac=1, random_state=1).reset_index(drop=True)


def _load_body_parts_training_frame():
    parts_manifest = os.path.join(THIS_FOLDER, "reports", "data_balance", "body_parts_manifest.csv")
    balance_manifest = os.path.join(THIS_FOLDER, "reports", "data_balance", "balanced_manifest.csv")

    if os.path.exists(parts_manifest):
        print(f"\nUsing body-parts manifest: {parts_manifest}")
        images = pd.read_csv(parts_manifest)
        if "Part" in images.columns and "Label" not in images.columns:
            images = images.rename(columns={"Part": "Label"})
    elif os.path.exists(balance_manifest):
        print(f"\nUsing balanced manifest: {balance_manifest}")
        images = pd.read_csv(balance_manifest)
        images = images[["Filepath", "Part"]].rename(columns={"Part": "Label"})
    else:
        print("\nNo balanced manifest — loading raw datasets...")
        return _prepare_body_part_dataset()

    images = _filter_images(images)
    if images.empty:
        raise RuntimeError("Balanced manifest produced no valid body-part images.")
    total_found = len(images)
    images, skipped = filter_valid_images(images)
    print_dataset_summary("Body-part dataset (balanced)", total_found, images, skipped)
    return images.sample(frac=1, random_state=1).reset_index(drop=True)


if __name__ == "__main__":
    audit_fracatlas_body_tags()
    images = _load_body_parts_training_frame()
    print(f"\nLabels found: {sorted(images['Label'].unique())}")
    print(f"Per-label counts:\n{images['Label'].value_counts().to_string()}")
    print(f"Models scheduled: {len(ARCHITECTURES)}")

    for architecture in ARCHITECTURES:
        try:
            train_body_part_model(architecture, images)
        except Exception as exc:
            print(f"Skipping {architecture}: {exc}")

    print("\nBody-part training complete.")
    print("Next: run training_fracture.py")
