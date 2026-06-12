"""Validation diagnostics and medically-oriented metrics for fracture training."""

import os

import numpy as np

try:
    import tensorflow as tf
except ImportError:
    tf = None

try:
    from sklearn.metrics import (
        auc,
        confusion_matrix,
        f1_score,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
    )
except ImportError:
    auc = confusion_matrix = f1_score = precision_recall_curve = None
    precision_score = recall_score = roc_auc_score = None


def binary_specificity(y_true, y_pred):
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0


def binary_false_positive_rate(y_true, y_pred):
    return 1.0 - binary_specificity(y_true, y_pred)


def evaluate_binary_predictions(y_true, y_prob_fractured, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob_fractured, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(int)

    if confusion_matrix is None:
        return {"threshold": threshold}

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    metrics = {
        "threshold": threshold,
        "confusion_matrix": cm.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": binary_specificity(y_true, y_pred),
        "false_positive_rate": binary_false_positive_rate(y_true, y_pred),
    }

    if len(np.unique(y_true)) > 1 and roc_auc_score is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_prob)
        metrics["pr_auc"] = float(auc(recall_vals, precision_vals))

    return metrics


def print_binary_metrics(metrics, title="Validation metrics"):
    print(f"\n--- {title} (threshold={metrics.get('threshold', 0.5):.2f}) ---")
    if "confusion_matrix" in metrics:
        print(f"Confusion matrix [[TN, FP], [FN, TP]]: {metrics['confusion_matrix']}")
    for key in ("precision", "recall", "f1", "specificity", "false_positive_rate", "roc_auc", "pr_auc"):
        if key in metrics:
            print(f"  {key}: {metrics[key]:.4f}")


def _as_numpy(value):
    if hasattr(value, "numpy") and callable(value.numpy):
        return value.numpy()
    return np.asarray(value)


def collect_fracture_probs(model, dataset, fractured_index=0):
    y_true = []
    y_prob = []
    for batch in dataset:
        if len(batch) == 3:
            images, labels, _weights = batch
        else:
            images, labels = batch
        preds = _as_numpy(model.predict(images, verbose=0))
        labels_np = np.argmax(_as_numpy(labels), axis=1)
        y_true.extend(labels_np.tolist())
        y_prob.extend(preds[:, fractured_index].tolist())
    return np.array(y_true), np.array(y_prob)


class EpochDiagnosticsCallback(tf.keras.callbacks.Callback):
    """End-of-epoch validation report prioritizing specificity / low FP."""

    def __init__(self, val_dataset, fractured_index=0, threshold=0.5, report_dir=None):
        super().__init__()
        self.val_dataset = val_dataset
        self.fractured_index = fractured_index
        self.threshold = threshold
        self.report_dir = report_dir
        self.best_specificity = -1.0
        self.best_f1 = -1.0

    def on_epoch_end(self, epoch, logs=None):
        if tf is None or evaluate_binary_predictions is None:
            return

        y_true, y_prob = collect_fracture_probs(
            self.model, self.val_dataset, fractured_index=self.fractured_index
        )
        y_true_binary = (y_true == self.fractured_index).astype(int)
        metrics = evaluate_binary_predictions(
            y_true_binary, y_prob, threshold=self.threshold
        )
        print_binary_metrics(metrics, title=f"Epoch {epoch + 1} validation")

        if logs is not None:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    logs[key] = value

        specificity = metrics.get("specificity", 0.0)
        f1 = metrics.get("f1", 0.0)
        if specificity >= self.best_specificity:
            self.best_specificity = specificity
        if f1 >= self.best_f1:
            self.best_f1 = f1

        if self.report_dir:
            os.makedirs(self.report_dir, exist_ok=True)
            out_path = os.path.join(self.report_dir, f"epoch_{epoch + 1:03d}_metrics.txt")
            with open(out_path, "w", encoding="utf-8") as handle:
                for key, value in metrics.items():
                    handle.write(f"{key}: {value}\n")


import tensorflow as tf

try:
    # TF 2.12+ / Keras 3
    _register = tf.keras.saving.register_keras_serializable
except AttributeError:
    # TF 2.9–2.11 (your version)
    _register = tf.keras.utils.register_keras_serializable

@_register(package="fracture_detection")
def specificity_fn(y_true, y_pred, fractured_index=0):
    y_true_labels = tf.argmax(y_true, axis=-1)
    y_pred_labels = tf.argmax(y_pred, axis=-1)
    normal_mask   = tf.cast(tf.not_equal(y_true_labels, fractured_index), tf.float32)
    pred_normal   = tf.cast(tf.not_equal(y_pred_labels, fractured_index), tf.float32)
    true_negative = tf.reduce_sum(normal_mask * pred_normal)
    actual_normal = tf.reduce_sum(normal_mask)
    return true_negative / (actual_normal + tf.keras.backend.epsilon())

def specificity_metric(fractured_index=0):
    """Keras metric: specificity for the normal class."""
    return tf.keras.metrics.MeanMetricWrapper(
        lambda y_true, y_pred: specificity_fn(y_true, y_pred, fractured_index),
        name="specificity"
    )
