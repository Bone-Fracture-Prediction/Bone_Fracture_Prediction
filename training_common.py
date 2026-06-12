"""Shared training utilities: conservative augmentation and callbacks."""

import os

import tensorflow as tf

from inference_config import FRACTURE_THRESHOLD_HIGH
from preprocessing import get_preprocess_input
from training_metrics import EpochDiagnosticsCallback, specificity_metric

AUTOTUNE = tf.data.AUTOTUNE


def conservative_augmentation_model():
    """Medical X-ray safe augmentations (minimal anatomy distortion)."""
    layers = [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.02),
        tf.keras.layers.RandomZoom(0.05),
        tf.keras.layers.RandomTranslation(0.02, 0.02),
    ]
    if hasattr(tf.keras.layers, "RandomContrast"):
        layers.append(tf.keras.layers.RandomContrast(0.05))
    return tf.keras.Sequential(layers, name="xray_augmentation_conservative")


def fracture_augmentation_model():
    """Stronger augmentations for fracture specialists (still anatomy-safe)."""
    layers = [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom((-0.15, 0.10)),
        tf.keras.layers.RandomTranslation(0.05, 0.05),
    ]
    if hasattr(tf.keras.layers, "RandomBrightness"):
        layers.append(tf.keras.layers.RandomBrightness(0.15))
    if hasattr(tf.keras.layers, "RandomContrast"):
        layers.append(tf.keras.layers.RandomContrast(0.15))
    return tf.keras.Sequential(layers, name="xray_augmentation_fracture")


def fracture_callbacks(
    architecture,
    part,
    weights_dir,
    val_dataset,
    fractured_index=0,
    monitor="val_specificity",
):
    report_dir = os.path.join(weights_dir, "reports", f"{architecture}_{part}")
    checkpoint_path = os.path.join(weights_dir, f"{architecture}_{part}_frac.keras")

    # CosineDecayRestarts on the optimizer — do not add ReduceLROnPlateau (conflicts).
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor=monitor,
            mode="max",
            save_best_only=True,
        ),
        EpochDiagnosticsCallback(
            val_dataset,
            fractured_index=fractured_index,
            threshold=FRACTURE_THRESHOLD_HIGH,
            report_dir=report_dir,
        ),
    ]


def body_part_callbacks(architecture, weights_dir):
    checkpoint_path = os.path.join(weights_dir, f"{architecture}_BodyParts.keras")
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
        ),
    ]


def binary_fracture_metrics():
    return [
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc"),
        specificity_metric(fractured_index=0),
    ]


def preprocess_for(architecture):
    return get_preprocess_input(architecture)
