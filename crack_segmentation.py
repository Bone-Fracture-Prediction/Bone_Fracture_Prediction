"""
Pixel-level crack segmentation — produces a mask and colored overlay.

Used in the GUI to show precise crack centerlines instead of a generic heatmap.
"""

import cv2
import numpy as np


def segment_cracks(gray: np.ndarray, sensitivity: float = 0.35) -> np.ndarray:
    """
    Returns uint8 binary mask: 255 = crack pixel.
    sensitivity lowered to 0.35 (was 0.55) — only strong ridge responses.
    Bone background and cortex edges are excluded.
    """
    gray = np.asarray(gray, dtype=np.uint8)
    if gray.ndim != 2:
        raise ValueError("Expected 2D grayscale image")

    # Exclude background (black areas) and cortex edges
    _, bone_mask = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
    inner_bone = cv2.erode(bone_mask,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (18, 18)))

    try:
        from skimage.filters import frangi
        from skimage.morphology import skeletonize

        img_f = gray.astype(np.float64) / 255.0
        # sigmas 1.0-3.0: ignore fine texture noise, catch real fracture width
        vessel_map = frangi(img_f, sigmas=np.arange(1.0, 3.5, 0.5),
                             black_ridges=True, beta=0.5, gamma=15)
        vessel_map = (vessel_map - vessel_map.min()) / (vessel_map.max() - vessel_map.min() + 1e-8)

        # Zero out outside inner bone (removes cortex + background)
        vessel_map[inner_bone == 0] = 0

        threshold = np.percentile(vessel_map[inner_bone > 0], 100 * (1 - sensitivity)) if inner_bone.sum() > 0 else 0.5
        binary = (vessel_map > threshold).astype(np.uint8)

        skeleton = skeletonize(binary).astype(np.uint8) * 255

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skeleton)
        cleaned = np.zeros_like(skeleton)
        for i in range(1, n_labels):
            if stats[i, cv2.CC_STAT_AREA] >= 20:  # raised from 8
                cleaned[labels == i] = 255
        return cleaned

    except ImportError:
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blurred, 60, 140)
        edges[inner_bone == 0] = 0
        return edges


def render_segmentation_overlay(
    gray: np.ndarray,
    crack_mask: np.ndarray,
    severity: str = "none",
) -> np.ndarray:
    """
    Returns BGR image with crack centerlines in severity-coded color.

    severity: 'none' | 'mild' | 'moderate' | 'severe'
    """
    color_map = {
        "none": (180, 180, 180),
        "mild": (0, 200, 255),
        "moderate": (0, 120, 255),
        "severe": (0, 50, 255),
    }
    color = color_map.get(severity, (0, 50, 255))

    base_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    visible = cv2.dilate(crack_mask, kernel)

    highlight = base_bgr.copy()
    highlight[visible > 0] = color

    return cv2.addWeighted(base_bgr, 0.55, highlight, 0.45, 0)
