"""Shared X-ray preprocessing helpers for training and inference consistency."""

import numpy as np

from inference_config import DEFAULT_IMG_SIZE

def get_preprocess_input(architecture):
    try:
        import tensorflow as tf
    except ImportError:
        return lambda batch: batch

    efficientnet_preprocess = tf.keras.applications.efficientnet.preprocess_input
    preprocessors = {
        "DenseNet201": tf.keras.applications.densenet.preprocess_input,
        "EfficientNetB0": efficientnet_preprocess,
        "EfficientNetB4": efficientnet_preprocess,
        "ResNet50": tf.keras.applications.resnet50.preprocess_input,
    }

    if architecture == "ConvNeXtTiny":
        convnext = getattr(tf.keras.applications, "convnext", None)
        if convnext is not None and hasattr(convnext, "preprocess_input"):
            return convnext.preprocess_input

    return preprocessors.get(architecture, lambda batch: batch)


def resize_rgb_float32(image, target_size=None):
    """Resize uint8/float RGB array to target_size using the same path as tf.data training."""
    if target_size is None:
        target_size = (DEFAULT_IMG_SIZE, DEFAULT_IMG_SIZE)

    height, width = int(target_size[0]), int(target_size[1])
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)

    try:
        import tensorflow as tf
    except ImportError:
        tf = None

    if tf is not None:
        tensor = tf.convert_to_tensor(array)
        if tensor.dtype != tf.float32:
            tensor = tf.cast(tensor, tf.float32)
        resized = tf.image.resize(tensor, [height, width], method="bilinear")
        return resized.numpy()

    import cv2
    return cv2.resize(array, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def apply_calibration(probabilities, temperature=1.0):
    """Temperature scaling on softmax probabilities (numpy vector)."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if temperature <= 0 or abs(temperature - 1.0) < 1e-6:
        return probs.astype(np.float32)

    logits = np.log(np.clip(probs, 1e-8, 1.0))
    scaled = logits / temperature
    scaled -= scaled.max()
    exp = np.exp(scaled)
    calibrated = exp / exp.sum()
    return calibrated.astype(np.float32)
