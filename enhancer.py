"""X-ray enhancement — delegates to advanced multi-stage pipeline."""

from advanced_enhancer import enhance_grayscale_array, enhance_xray_advanced


def enhance_xray(path, target_size=None):
    """Return enhanced grayscale uint8 (cached). Backward-compatible API."""
    return enhance_xray_advanced(path, target_size=target_size)
