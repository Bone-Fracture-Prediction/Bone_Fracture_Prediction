import os

import cv2
import numpy as np
from PIL import Image, ImageFile

# Allow inference/training to continue on slightly truncated JPEGs.
ImageFile.LOAD_TRUNCATED_IMAGES = True

try:
    import pydicom
except ImportError:
    pydicom = None

_RESAMPLE_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR")


def is_dicom(path):
    return os.path.splitext(path)[1].lower() == ".dcm"


def _first_value(value):
    if isinstance(value, (list, tuple)):
        return value[0]
    if hasattr(value, "__iter__") and not isinstance(value, (str, bytes)):
        try:
            return value[0]
        except (TypeError, IndexError):
            pass
    return value


def normalize_to_uint8(array):
    array = np.asarray(array, dtype=np.float32)
    finite = np.isfinite(array)
    if not finite.any():
        return np.zeros(array.shape, dtype=np.uint8)

    valid = array[finite]
    min_value = float(valid.min())
    max_value = float(valid.max())

    if max_value - min_value < 1e-6:
        return np.zeros(array.shape, dtype=np.uint8)

    normalized = (array - min_value) / (max_value - min_value)
    normalized = np.clip(normalized * 255.0, 0, 255)
    return normalized.astype(np.uint8)


def _load_dicom_grayscale(path):
    if pydicom is None:
        raise RuntimeError("pydicom is required to load DICOM images.")

    dataset = pydicom.dcmread(path)
    pixels = dataset.pixel_array.astype(np.float32)

    slope = float(getattr(dataset, "RescaleSlope", 1.0))
    intercept = float(getattr(dataset, "RescaleIntercept", 0.0))
    pixels = pixels * slope + intercept

    center = getattr(dataset, "WindowCenter", None)
    width = getattr(dataset, "WindowWidth", None)
    if center is not None and width is not None:
        center = float(_first_value(center))
        width = max(float(_first_value(width)), 1.0)
        low = center - width / 2.0
        high = center + width / 2.0
        pixels = np.clip(pixels, low, high)

    if getattr(dataset, "PhotometricInterpretation", "").upper() == "MONOCHROME1":
        pixels = pixels.max() - pixels

    return normalize_to_uint8(pixels)


def load_xray_grayscale(path, target_size=None):
    if is_dicom(path):
        image = _load_dicom_grayscale(path)
    else:
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            image = np.array(Image.open(path).convert("L"))

    if target_size is not None:
        image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)

    return image


def load_xray_rgb(path, target_size=None):
    if is_dicom(path):
        grayscale = load_xray_grayscale(path, target_size=target_size)
        return cv2.cvtColor(grayscale, cv2.COLOR_GRAY2RGB)

    try:
        image = Image.open(path)
        image.load()
        image = image.convert("RGB")
    except OSError:
        grayscale = load_xray_grayscale(path, target_size=target_size)
        return cv2.cvtColor(grayscale, cv2.COLOR_GRAY2RGB)

    if target_size is not None:
        image = image.resize(target_size, _RESAMPLE_BILINEAR)
    return np.array(image)


def load_xray_bgr(path, target_size=None):
    rgb = load_xray_rgb(path, target_size=target_size)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
