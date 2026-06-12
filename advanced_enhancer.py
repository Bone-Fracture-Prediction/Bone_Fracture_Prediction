"""
Multi-stage X-ray enhancement for bone detail and thin-structure (crack) visibility.

Pipeline: denoise -> multi-scale CLAHE -> bone mask -> local contrast -> unsharp mask
"""

import hashlib
import os

import cv2
import numpy as np

from medical_image import load_xray_grayscale

PROJECT_FOLDER = os.path.dirname(os.path.abspath(__file__))
ADVANCED_CACHE_DIR = os.path.join(PROJECT_FOLDER, "cache", "enhanced_advanced")
CACHE_VERSION = "v2"


def _cache_path(source_path):
    stat = os.stat(source_path)
    key = f"{CACHE_VERSION}|{os.path.abspath(source_path)}|{stat.st_size}|{stat.st_mtime_ns}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return os.path.join(ADVANCED_CACHE_DIR, f"{digest}.png")


def _bone_mask(gray):
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


def enhance_grayscale_array(gray, use_bone_mask=True):
    """Run full enhancement on a uint8 grayscale image."""
    gray = np.asarray(gray, dtype=np.uint8)
    if gray.ndim != 2:
        raise ValueError("Expected 2D grayscale image")

    denoised = cv2.fastNlMeansDenoising(gray, None, h=8, templateWindowSize=7, searchWindowSize=21)

    clahe_fine = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_coarse = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(16, 16))
    fine = clahe_fine.apply(denoised)
    coarse = clahe_coarse.apply(denoised)
    multi = cv2.addWeighted(fine, 0.65, coarse, 0.35, 0)

    if use_bone_mask:
        mask = _bone_mask(multi)
        mask_f = (mask.astype(np.float32) / 255.0)
        local_mean = cv2.GaussianBlur(multi.astype(np.float32), (31, 31), 0)
        corrected = multi.astype(np.float32) + (multi.astype(np.float32) - local_mean) * 0.35
        multi = np.clip(
            multi.astype(np.float32) * (1.0 - mask_f) + corrected * mask_f,
            0,
            255,
        ).astype(np.uint8)

    blurred = cv2.GaussianBlur(multi, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(multi, 1.45, blurred, -0.45, 0)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

    # Top-hat boosts thin dark lines (potential cortical breaks)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    tophat = cv2.morphologyEx(sharpened, cv2.MORPH_BLACKHAT, kernel)
    detail = cv2.addWeighted(sharpened, 1.0, tophat, 0.55, 0)
    return np.clip(detail, 0, 255).astype(np.uint8)


def enhance_xray_advanced(path, target_size=None):
    """Load and enhance an X-ray file with disk cache."""
    cache_file = _cache_path(path)
    if os.path.exists(cache_file):
        cached = cv2.imread(cache_file, cv2.IMREAD_GRAYSCALE)
        if cached is not None:
            if target_size is not None:
                return cv2.resize(cached, target_size, interpolation=cv2.INTER_LINEAR)
            return cached

    gray = load_xray_grayscale(path)
    enhanced = enhance_grayscale_array(gray)

    os.makedirs(ADVANCED_CACHE_DIR, exist_ok=True)
    cv2.imwrite(cache_file, enhanced)

    if target_size is not None:
        return cv2.resize(enhanced, target_size, interpolation=cv2.INTER_LINEAR)
    return enhanced


def enhance_xray_rgb(path, target_size=None):
    """Return 3-channel float32 RGB in 0-255 range."""
    gray = enhance_xray_advanced(path, target_size=target_size)
    return np.stack([gray, gray, gray], axis=-1).astype(np.float32)
