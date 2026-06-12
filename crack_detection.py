"""
Classical + morphology crack / cortical break detector for X-rays.

Uses Frangi vesselness (thin dark ridges), top-hat filtering, Hough lines,
and curved-contour analysis. Produces a crack score, severity tier, and overlay.
"""

from dataclasses import dataclass, asdict
import os

import cv2
import numpy as np

from advanced_enhancer import enhance_grayscale_array
from medical_image import load_xray_grayscale

SEVERITY_NONE = "none"
SEVERITY_MILD = "mild"
SEVERITY_MODERATE = "moderate"
SEVERITY_SEVERE = "severe"


@dataclass
class CrackAnalysis:
    crack_score: float
    severity: str
    line_count: int
    total_line_length_px: float
    edge_density: float
    ridge_density: float
    curved_score: float
    description: str

    def to_dict(self):
        return asdict(self)


def _ridge_enhancement_legacy(gray):
    """Multi-orientation Hessian-style ridge emphasis (OpenCV only)."""
    gray_f = gray.astype(np.float32) / 255.0
    responses = []
    for ksize in (3, 5):
        for sigma in (1.0, 1.8, 2.6):
            blurred = cv2.GaussianBlur(gray_f, (ksize | 1, ksize | 1), sigma)
            gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
            gxx = cv2.Sobel(gx, cv2.CV_32F, 1, 0, ksize=3)
            gyy = cv2.Sobel(gy, cv2.CV_32F, 0, 1, ksize=3)
            gxy = cv2.Sobel(gx, cv2.CV_32F, 0, 1, ksize=3)
            trace = gxx + gyy
            det = gxx * gyy - gxy * gxy
            disc = np.maximum(trace * trace - 4.0 * det, 0.0)
            l1 = 0.5 * (trace + np.sqrt(disc))
            l2 = 0.5 * (trace - np.sqrt(disc))
            ridge = np.maximum(-l2, 0.0) - 0.5 * np.maximum(l1, 0.0)
            responses.append(np.clip(ridge, 0, None))
    combined = np.mean(responses, axis=0)
    combined = (combined - combined.min()) / (combined.max() - combined.min() + 1e-8)
    return (combined * 255).astype(np.uint8)


def _ridge_enhancement(gray):
    """
    Frangi vesselness filter — thin dark ridges on bright bone.
    Falls back to legacy Hessian if scikit-image is unavailable.
    """
    try:
        from skimage.filters import frangi

        img_f = gray.astype(np.float64) / 255.0
        response = frangi(
            img_f,
            sigmas=np.arange(0.5, 3.0, 0.5),
            black_ridges=True,
            beta=0.5,
            gamma=15,
        )
        response = (response - response.min()) / (response.max() - response.min() + 1e-8)
        return (response * 255).astype(np.uint8)
    except ImportError:
        return _ridge_enhancement_legacy(gray)


def _curved_fracture_score(binary_mask):
    """Detect arc/oblique fractures that straight Hough lines miss."""
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    score = 0.0
    for cnt in contours:
        perimeter = cv2.arcLength(cnt, False)
        if perimeter < 15:
            continue
        area = cv2.contourArea(cnt) + 1e-6
        elongation = (perimeter ** 2) / (4 * np.pi * area)
        if elongation > 5:
            score += min(1.0, perimeter / 120.0)
    return min(1.0, score / 8.0)


def _line_features(edges, min_length=18):
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=35,
        minLineLength=min_length,
        maxLineGap=6,
    )
    if lines is None:
        return 0, 0.0

    total_length = 0.0
    for segment in lines:
        x1, y1, x2, y2 = segment[0]
        total_length += float(np.hypot(x2 - x1, y2 - y1))
    return len(lines), total_length


def _structural_line_evidence(line_count, total_line_length_px, curved_score):
    return (
        line_count >= 2
        or total_line_length_px >= 35.0
        or curved_score >= 0.12
    )


def _severity_from_score(score):
    if score < 0.18:
        return SEVERITY_NONE, "No significant linear discontinuity detected."
    if score < 0.38:
        return SEVERITY_MILD, "Mild linear features — may be normal trabecular pattern."
    if score < 0.58:
        return SEVERITY_MODERATE, "Moderate crack-like features — clinical review advised."
    return SEVERITY_SEVERE, "Strong crack-like linear features detected."


def analyze_cracks_from_gray(gray, enhanced=None):
    """Detect crack-like structures on grayscale uint8 image."""
    gray = np.asarray(gray, dtype=np.uint8)
    if enhanced is None:
        enhanced = enhance_grayscale_array(gray)

    h, w = enhanced.shape[:2]
    area = float(h * w)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    tophat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, kernel)
    ridge = _ridge_enhancement(enhanced)

    combined = cv2.addWeighted(tophat, 0.55, ridge, 0.45, 0)
    combined = cv2.GaussianBlur(combined, (3, 3), 0)

    _, binary = cv2.threshold(combined, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    edges = cv2.Canny(combined, 40, 120)
    line_count, line_length = _line_features(edges)
    curved_score = _curved_fracture_score(binary)

    edge_density = float(np.count_nonzero(edges)) / area
    ridge_density = float(np.count_nonzero(binary)) / area
    length_norm = min(1.0, line_length / (np.sqrt(area) * 12.0))

    ridge_norm = min(1.0, ridge_density * 60.0)
    edge_norm = min(1.0, edge_density * 40.0)
    count_norm = min(1.0, line_count / 40.0)

    crack_score = float(np.clip(
        0.30 * ridge_norm
        + 0.20 * edge_norm
        + 0.25 * length_norm
        + 0.10 * count_norm
        + 0.15 * curved_score,
        0.0,
        1.0,
    ))

    severity, description = _severity_from_score(crack_score)
    if severity == SEVERITY_SEVERE and not _structural_line_evidence(
        line_count, line_length, curved_score
    ):
        severity = SEVERITY_MODERATE
        description = "Elevated ridge response without confirmed line structure — review advised."

    return CrackAnalysis(
        crack_score=crack_score,
        severity=severity,
        line_count=line_count,
        total_line_length_px=line_length,
        edge_density=edge_density,
        ridge_density=ridge_density,
        curved_score=curved_score,
        description=description,
    )


def analyze_cracks(image_path):
    """Load image and run crack analysis."""
    gray = load_xray_grayscale(image_path)
    enhanced = enhance_grayscale_array(gray)
    return analyze_cracks_from_gray(gray, enhanced=enhanced)


def render_crack_overlay(image_path, output_path=None, alpha=0.55):
    """
    Build a BGR overlay highlighting detected crack-like structures.
    Uses pixel segmentation when scikit-image is available, else JET heatmap.
    """
    gray = load_xray_grayscale(image_path)
    enhanced = enhance_grayscale_array(gray)
    analysis = analyze_cracks_from_gray(gray, enhanced=enhanced)

    try:
        from crack_segmentation import render_segmentation_overlay, segment_cracks

        mask = segment_cracks(enhanced, sensitivity=0.55)
        overlay = render_segmentation_overlay(enhanced, mask, severity=analysis.severity)
    except Exception:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        tophat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, kernel)
        ridge = _ridge_enhancement(enhanced)
        heat = cv2.addWeighted(tophat, 0.6, ridge, 0.4, 0)
        heat = cv2.GaussianBlur(heat, (5, 5), 0)
        heat = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX)

        base = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(base, 1.0 - alpha, heat_color, alpha, 0)

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        cv2.imwrite(output_path, overlay)

    return overlay, analysis
