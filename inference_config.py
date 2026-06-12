"""Shared inference thresholds and image defaults (env-overridable)."""

import os

# Match training default; legacy ResNet checkpoints may still be 224 or 384 via model input_shape.
DEFAULT_IMG_SIZE = 224

# Balanced thresholds — not too high (miss fractures), not too low (false positives)
FRACTURE_THRESHOLD_HIGH = float(os.environ.get("FRACTURE_THRESHOLD_HIGH", "0.58"))
FRACTURE_THRESHOLD_LOW  = float(os.environ.get("FRACTURE_THRESHOLD_LOW",  "0.26"))

# When parts router confidence is below this, try top-2 body-part fracture models.
PART_ROUTING_CONFIDENCE_MIN = float(os.environ.get("PART_ROUTING_CONFIDENCE_MIN", "0.55"))

# Optional temperature scaling for softmax calibration (1.0 = off).
CALIBRATION_TEMPERATURE = float(os.environ.get("CALIBRATION_TEMPERATURE", "1.0"))

_THIS_CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.environ.get("FRACTURE_WEIGHTS_DIR", os.path.join(_THIS_CONFIG_DIR, "weights"))

# Fuse CNN output with classical crack detector (reduces false positives).
USE_CRACK_FUSION = os.environ.get("USE_CRACK_FUSION", "1") == "1"
CRACK_FUSION_WEIGHT = float(os.environ.get("CRACK_FUSION_WEIGHT", "1.0"))

# Per-body-part thresholds (Hand/Elbow fractures are subtler)
PART_THRESHOLDS = {
    "Hand":     {"high": 0.56, "low": 0.25},
    "Elbow":    {"high": 0.56, "low": 0.25},
    "Shoulder": {"high": 0.58, "low": 0.26},
    "Hip":      {"high": 0.56, "low": 0.25},
    "Leg":      {"high": 0.58, "low": 0.26},
}


def get_thresholds(body_part: str):
    return PART_THRESHOLDS.get(body_part, {
        "high": FRACTURE_THRESHOLD_HIGH,
        "low":  FRACTURE_THRESHOLD_LOW,
    })