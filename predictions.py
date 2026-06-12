import os
import json
import threading
from dataclasses import dataclass

import cv2
import numpy as np

tf = None
TF_IMPORT_ERROR = None
_TF_CHECKED = False
_TF_LOCK = threading.Lock()

from advanced_enhancer import enhance_xray_advanced
from crack_detection import analyze_cracks
from fusion_inference import fuse_cnn_and_crack
from inference_config import (
    CALIBRATION_TEMPERATURE,
    DEFAULT_IMG_SIZE,
    FRACTURE_THRESHOLD_HIGH,
    FRACTURE_THRESHOLD_LOW,
    PART_ROUTING_CONFIDENCE_MIN,
    USE_CRACK_FUSION,
    WEIGHTS_DIR,
    get_thresholds,
)
from crack_detection import SEVERITY_MILD, SEVERITY_NONE, SEVERITY_SEVERE
from medical_image import load_xray_rgb
from preprocessing import apply_calibration, get_preprocess_input, resize_rgb_float32


ARCHITECTURE_PRIORITY = [
    "DenseNet201",
    "EfficientNetB4",
    "EfficientNetB0",
    "ConvNeXtTiny",
    "ResNet50",
]
NEW_ARCHITECTURES = ARCHITECTURE_PRIORITY[:-1]

categories_parts = ["Elbow", "Hand", "Hip", "Leg", "Shoulder"]
legacy_categories_parts = ["Elbow", "Hand", "Shoulder"]
categories_fracture = ["fractured", "normal"]

_MODEL_CACHE = {}
_LOAD_ERRORS = {}


@dataclass
class ModelBundle:
    architecture: str
    model: object
    path: str
    preprocess_input: object
    labels: list
    target_size: tuple


def _crack_field(crack_analysis, name, default=None):
    if crack_analysis is None:
        return default
    if isinstance(crack_analysis, dict):
        return crack_analysis.get(name, default)
    return getattr(crack_analysis, name, default)


def clear_model_cache():
    """Call after retraining so inference loads fresh weights."""
    global _MODEL_CACHE, _LOAD_ERRORS
    _MODEL_CACHE = {}
    _LOAD_ERRORS = {}
    if tf is not None:
        tf.keras.backend.clear_session()
    print("[predictions] Model cache cleared.")


def classify_fracture_result(
    fractured_probability,
    threshold_high=None,
    threshold_low=None,
    crack_analysis=None,
):
    threshold_high = FRACTURE_THRESHOLD_HIGH if threshold_high is None else threshold_high
    threshold_low  = FRACTURE_THRESHOLD_LOW  if threshold_low  is None else threshold_low
    fractured_probability = float(np.clip(fractured_probability, 0.0, 1.0))

    crack_score    = float(crack_analysis.crack_score)              if crack_analysis else 0.0
    crack_severity = crack_analysis.severity                         if crack_analysis else "none"
    line_count     = crack_analysis.line_count                       if crack_analysis else 0
    curved_score   = getattr(crack_analysis, "curved_score", 0.0)   if crack_analysis else 0.0

    # This print MUST appear in terminal — if it doesn't, wrong function is running
    print(f"[CLASSIFY] fused={fractured_probability:.3f} crack={crack_score:.3f} "
          f"sev={crack_severity} lines={line_count} curved={curved_score:.3f} "
          f"hi={threshold_high:.2f} lo={threshold_low:.2f}")

    # ── RULE 1: Strong structural fracture ────────────────────────────────
    # crack detector found real linear fracture lines AND CNN is not healthy
    # Covers: displaced fractures, comminuted fractures, clear breaks
    if (crack_severity == "severe"
            and crack_score >= 0.60
            and line_count >= 20
            and fractured_probability >= 0.26):
        conf = max(fractured_probability, crack_score * 0.88) * 100.0
        print(f"[CLASSIFY] → RULE1 FRACTURED {conf:.1f}%")
        return {"label": "fractured", "confidence": conf,
                "confidence_tier": "crack_confirmed"}

    # ── RULE 2: Dislocation / joint displacement ──────────────────────────
    # Bones out of alignment: very high curved score + CNN uncertain (not high)
    # Key: dislocations have LOW CNN because model sees unusual geometry
    # Healthy spread hands: have HIGH CNN + moderate curved
    if (curved_score >= 0.80
            and fractured_probability < 0.42   # CNN must NOT be confident healthy
            and crack_score >= 0.22
            and line_count >= 10):
        label = "fractured" if fractured_probability >= 0.35 else "suspected_fracture"
        conf  = max(fractured_probability, curved_score * 0.78) * 100.0
        print(f"[CLASSIFY] → RULE2 DISLOCATION {label} {conf:.1f}%")
        return {"label": label, "confidence": conf,
                "confidence_tier": "dislocation"}

    # ── RULE 3: CNN confident fracture ────────────────────────────────────
    if fractured_probability >= threshold_high:
        print(f"[CLASSIFY] → RULE3 CNN FRACTURED")
        return {"label": "fractured",
                "confidence": fractured_probability * 100.0,
                "confidence_tier": "high"}

    # ── RULE 4: Uncertain zone — require STRONG crack agreement ──────────
    # Do NOT flag on mild crack alone — that's normal bone texture
    if fractured_probability >= threshold_low:
        crack_strong = (
            (crack_score >= 0.55 and line_count >= 18)   # both elevated
            or (crack_severity == "severe" and line_count >= 15)
            or (crack_severity == "moderate" and crack_score >= 0.50 and line_count >= 20)
        )
        if crack_strong:
            print(f"[CLASSIFY] → RULE4 SUSPECTED")
            return {"label": "suspected_fracture",
                    "confidence": fractured_probability * 100.0,
                    "confidence_tier": "elevated"}
        print(f"[CLASSIFY] → RULE4 NORMAL (weak crack evidence)")
        return {"label": "normal",
                "confidence": (1.0 - fractured_probability) * 100.0,
                "confidence_tier": "low"}

    # ── RULE 5: CNN says healthy ──────────────────────────────────────────
    print(f"[CLASSIFY] → RULE5 NORMAL")
    return {"label": "normal",
            "confidence": (1.0 - fractured_probability) * 100.0,
            "confidence_tier": "high"}


def _get_tf():
    global tf, TF_IMPORT_ERROR, _TF_CHECKED
    if _TF_CHECKED:
        return tf

    with _TF_LOCK:
        if _TF_CHECKED:
            return tf
        try:
            import tensorflow as tensorflow
            tf = tensorflow
            TF_IMPORT_ERROR = None
            _configure_gpu_memory()
        except Exception as exc:
            tf = None
            TF_IMPORT_ERROR = exc
        finally:
            _TF_CHECKED = True
    return tf


def _configure_gpu_memory():
    if tf is None:
        return
    try:
        gpus = tf.config.experimental.list_physical_devices("GPU")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass


def _preprocess_for(architecture):
    _get_tf()
    return get_preprocess_input(architecture)


def _candidate_paths(architecture, model_name):
    base = (
        f"{architecture}_BodyParts"
        if model_name == "Parts"
        else f"{architecture}_{model_name}_frac"
    )
    return [
        os.path.join(WEIGHTS_DIR, f"{base}.keras"),
        os.path.join(WEIGHTS_DIR, f"{base}.h5"),
    ]


def _load_labels(path):
    root, _extension = os.path.splitext(path)
    labels_path = f"{root}_labels.json"
    if not os.path.exists(labels_path):
        return None
    try:
        with open(labels_path, "r", encoding="utf-8") as labels_file:
            labels = json.load(labels_file)
        return labels if isinstance(labels, list) else None
    except Exception as exc:
        _LOAD_ERRORS.setdefault("labels", []).append(f"{labels_path}: {exc}")
        return None


def _model_target_size(loaded_model):
    input_shape = loaded_model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    try:
        height = input_shape[1]
        width = input_shape[2]
    except (TypeError, IndexError):
        return (DEFAULT_IMG_SIZE, DEFAULT_IMG_SIZE)

    if height is None or width is None:
        return (DEFAULT_IMG_SIZE, DEFAULT_IMG_SIZE)
    return (int(width), int(height))

def _try_load_model(abs_path, architecture, model_name):
    try:
        from training_metrics import specificity_metric, specificity_fn
    except Exception:
        specificity_fn = None

    try:
        model = tf.keras.models.load_model(abs_path)
        print(f"[model] Loaded OK: {architecture} for '{model_name}'")
        return model
    except Exception as e1:
        if "specificity" not in str(e1) and "MeanMetricWrapper" not in str(e1):
            print(f"[model] FAILED to load {abs_path}: {e1}")
            _LOAD_ERRORS.setdefault(model_name, []).append(f"{abs_path}: {e1}")
            return None

    try:
        model = tf.keras.models.load_model(abs_path, compile=False)
        model.compile(
            optimizer="adam",
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )
        print(f"[model] Loaded OK (compile=False): {architecture} for '{model_name}'")
        return model
    except Exception as e2:
        print(f"[model] FAILED both load attempts for {abs_path}: {e2}")
        _LOAD_ERRORS.setdefault(model_name, []).append(f"{abs_path}: {e2}")
        return None


def _load_bundle(architecture, model_name):
    _get_tf()
    for path in _candidate_paths(architecture, model_name):
        abs_path = os.path.abspath(path)
        if not os.path.exists(abs_path):
            print(f"[model] Not found: {abs_path}")
            continue
        print(f"[model] Loading: {abs_path}")
        loaded_model = _try_load_model(abs_path, architecture, model_name)
        if loaded_model is not None:
            return ModelBundle(
                architecture=architecture,
                model=loaded_model,
                path=abs_path,
                preprocess_input=_preprocess_for(architecture),
                labels=_load_labels(abs_path),
                target_size=_model_target_size(loaded_model),
            )
    return None


def _load_models(model_name):
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    if _get_tf() is None:
        _LOAD_ERRORS.setdefault(model_name, []).append(f"TensorFlow unavailable: {TF_IMPORT_ERROR}")
        _MODEL_CACHE[model_name] = []
        return _MODEL_CACHE[model_name]

    new_bundles = []
    for architecture in NEW_ARCHITECTURES:
        bundle = _load_bundle(architecture, model_name)
        if bundle is not None:
            new_bundles.append(bundle)

    if new_bundles:
        _MODEL_CACHE[model_name] = new_bundles
        return new_bundles

    fallback = _load_bundle("ResNet50", model_name)
    if fallback is None and model_name != "Parts":
        fallback = _load_bundle("ResNet50", "Universal")
    _MODEL_CACHE[model_name] = [fallback] if fallback is not None else []
    return _MODEL_CACHE[model_name]


def get_loaded_model_paths(model_name="Parts"):
    return [bundle.path for bundle in _load_models(model_name)]


def get_last_load_errors(model_name="Parts"):
    return _LOAD_ERRORS.get(model_name, [])


def _labels_for_part_prediction(prediction_raw, used_bundles):
    output_count = int(np.asarray(prediction_raw).shape[-1])
    if used_bundles and used_bundles[0].labels and len(used_bundles[0].labels) == output_count:
        return used_bundles[0].labels
    if output_count == len(legacy_categories_parts):
        return legacy_categories_parts
    if output_count == len(categories_parts):
        return categories_parts
    return categories_parts[:output_count]


def _prepare_rgb_batch(img_path, bundle):
    from scipy.ndimage import rotate as ndrotate

    target_size = bundle.target_size
    base_rgb = load_xray_rgb(img_path, target_size=target_size).astype(np.float32)

    x_orig = resize_rgb_float32(base_rgb, target_size=target_size)
    x_flip = np.flip(x_orig, axis=1).copy()
    x_vflip = np.flip(x_orig, axis=0).copy()
    x_rot5 = ndrotate(x_orig, 5, reshape=False, mode="nearest").astype(np.float32)
    x_rotn5 = ndrotate(x_orig, -5, reshape=False, mode="nearest").astype(np.float32)
    x_bright = np.clip(x_orig * 1.12, 0, 255).astype(np.float32)
    x_dark = np.clip(x_orig * 0.88, 0, 255).astype(np.float32)

    enhanced = enhance_xray_advanced(img_path, target_size=target_size)
    x_enh = np.stack([enhanced, enhanced, enhanced], axis=-1).astype(np.float32)

    return np.stack(
        [x_orig, x_flip, x_vflip, x_rot5, x_rotn5, x_bright, x_dark, x_enh],
        axis=0,
    )


def _build_tta_batch(img_path, bundle):
    rgb_batch = _prepare_rgb_batch(img_path, bundle)
    return bundle.preprocess_input(rgb_batch)


def _predict_with_tta(img_path, bundle):
    tta_batch = _build_tta_batch(img_path, bundle)
    tta_preds = bundle.model.predict(tta_batch, verbose=0, batch_size=tta_batch.shape[0])
    return np.mean(tta_preds, axis=0)


def warm_model_cache():
    if _get_tf() is None:
        return
    get_loaded_model_paths("Parts")
    for part in categories_parts:
        get_loaded_model_paths(part)


def _ensemble_predict(img_path, model_name):
    bundles = _load_models(model_name)
    if not bundles:
        return None, [], 0.0

    predictions = []
    used_bundles = []
    expected_shape = None

    for bundle in bundles:
        prediction = np.asarray(_predict_with_tta(img_path, bundle), dtype=np.float32)
        if expected_shape is None:
            expected_shape = prediction.shape
        if prediction.shape != expected_shape:
            _LOAD_ERRORS.setdefault(model_name, []).append(
                f"Skipped {bundle.path}: output shape {prediction.shape} does not match {expected_shape}"
            )
            continue
        predictions.append(prediction)
        used_bundles.append(bundle)

    if not predictions:
        return None, [], 0.0

    stacked = np.stack(predictions, axis=0)
    mean_pred = np.mean(stacked, axis=0)
    uncertainty = float(np.std(stacked[:, 0])) if len(predictions) > 1 else 0.0
    return mean_pred, used_bundles, uncertainty


def get_heatmap_model_and_input(img_path, model_name):
    bundles = _load_models(model_name)
    if not bundles:
        return None, None

    bundle = bundles[0]
    input_batch = _build_tta_batch(img_path, bundle)[:1]
    return bundle.model, input_batch


def predict_parts_with_probs(img_path, debug=False):
    if _get_tf() is None:
        return None, 0.0, {}

    prediction_raw, used_bundles, _ = _ensemble_predict(img_path, "Parts")
    if prediction_raw is None:
        return None, 0.0, {}

    labels = _labels_for_part_prediction(prediction_raw, used_bundles)
    predicted_class = int(np.argmax(prediction_raw))
    if predicted_class >= len(labels):
        return None, 0.0, {}

    body_part = labels[predicted_class]
    confidence = float(prediction_raw[predicted_class])
    prob_dict = {label: float(prediction_raw[i]) for i, label in enumerate(labels)}

    if debug and used_bundles:
        print(
            f"[routing] body_part={body_part} conf={confidence:.4f} "
            f"arch={used_bundles[0].architecture} "
            f"probs={dict((k, round(v, 4)) for k, v in prob_dict.items())}"
        )
    return body_part, confidence, prob_dict


def predict_fracture(img_path, body_part, debug=False):
    if _get_tf() is None:
        return f"TensorFlow unavailable: {TF_IMPORT_ERROR}"

    prediction_raw, used_bundles, cnn_uncertainty = _ensemble_predict(img_path, body_part)
    if prediction_raw is None:
        return f"Model not trained for {body_part}"

    calibrated = apply_calibration(prediction_raw, temperature=CALIBRATION_TEMPERATURE)
    cnn_fractured_probability = float(calibrated[0])
    cnn_normal_probability = (
        float(calibrated[1]) if len(calibrated) > 1 else 1.0 - cnn_fractured_probability
    )

    crack_analysis = analyze_cracks(img_path)
    if USE_CRACK_FUSION:
        fused_prob, fusion_conf = fuse_cnn_and_crack(
            cnn_fractured_prob=cnn_fractured_probability,
            crack=crack_analysis,
            cnn_uncertainty=cnn_uncertainty if cnn_uncertainty else None,
        )
        fractured_probability = fused_prob
    else:
        fractured_probability = cnn_fractured_probability
        fusion_conf = 0.0

    normal_probability = 1.0 - fractured_probability

    thresholds = get_thresholds(body_part)
    decision = classify_fracture_result(
        fractured_probability,
        threshold_high=thresholds["high"],
        threshold_low=thresholds["low"],
        crack_analysis=crack_analysis,
    )

    result = {
        "label": decision["label"],
        "confidence": float(decision["confidence"]),
        "confidence_tier": decision["confidence_tier"],
        "probabilities": {
            "fractured": fractured_probability,
            "normal": normal_probability,
            "cnn_fractured": cnn_fractured_probability,
            "cnn_normal": cnn_normal_probability,
        },
        "crack_analysis": crack_analysis.to_dict(),
        "thresholds": thresholds,
        "models": [bundle.architecture for bundle in used_bundles],
        "model_paths": [bundle.path for bundle in used_bundles],
        "uncertainty": {
            "ensemble_std": cnn_uncertainty,
            "fusion_confidence": fusion_conf,
            "reliable": cnn_uncertainty < 0.15 and fusion_conf > 0.6,
        },
        "routing": {
            "fracture_model": body_part,
            "architectures": [bundle.architecture for bundle in used_bundles],
            "input_size": list(used_bundles[0].target_size) if used_bundles else None,
            "preprocess": used_bundles[0].architecture if used_bundles else None,
        },
    }

    if debug and used_bundles:
        bundle = used_bundles[0]
        print(
            f"[inference] part={body_part} "
            f"arch={bundle.architecture} "
            f"cnn_fractured={cnn_fractured_probability:.4f} "
            f"fused_fractured={fractured_probability:.4f} "
            f"crack_score={crack_analysis.crack_score:.4f} "
            f"crack_severity={crack_analysis.severity} "
            f"label={result['label']}"
        )

    return result


def predict_fracture_routed(img_path, debug=False):
    if _get_tf() is None:
        return "Unknown", f"TensorFlow unavailable: {TF_IMPORT_ERROR}", {}

    raw_parts, parts_bundles, parts_unc = _ensemble_predict(img_path, "Parts")
    if raw_parts is None:
        return "Unknown", "Parts model unavailable", {}

    labels      = _labels_for_part_prediction(raw_parts, parts_bundles)
    sorted_idx  = np.argsort(raw_parts)[::-1]
    primary_idx  = int(sorted_idx[0])
    primary_conf = float(raw_parts[primary_idx])
    body_part    = labels[primary_idx] if primary_idx < len(labels) else "Unknown"

    if debug:
        prob_dict = {labels[i]: float(raw_parts[i]) for i in range(len(labels))}
        print(f"[routing] top part={body_part} conf={primary_conf:.3f} all={prob_dict}")

    LEG_CONFIDENCE_MINIMUM = 0.70
    if body_part == "Leg" and primary_conf < LEG_CONFIDENCE_MINIMUM and len(sorted_idx) > 1:
        for alt_idx in sorted_idx[1:]:
            alt_part = labels[alt_idx] if alt_idx < len(labels) else None
            if alt_part and alt_part != "Leg":
                if debug:
                    print(f"[routing] Overriding Leg ({primary_conf:.2f}) → {alt_part} "
                          f"({float(raw_parts[alt_idx]):.2f})")
                body_part    = alt_part
                primary_conf = float(raw_parts[alt_idx])
                break

    fracture_data = predict_fracture(img_path, body_part, debug=debug)

    if primary_conf < 0.65 and len(sorted_idx) > 1:
        second_idx  = int(sorted_idx[1])
        second_conf = float(raw_parts[second_idx])
        second_part = labels[second_idx] if second_idx < len(labels) else None

        if second_part and second_part in categories_parts and second_conf > 0.15:
            if debug:
                print(f"[routing] low confidence ({primary_conf:.2f}), "
                      f"trying fallback part={second_part} ({second_conf:.2f})")
            fracture_data_2 = predict_fracture(img_path, second_part, debug=debug)

            if isinstance(fracture_data_2, dict) and isinstance(fracture_data, dict):
                p1 = fracture_data.get("probabilities",   {}).get("fractured", 0.0)
                p2 = fracture_data_2.get("probabilities", {}).get("fractured", 0.0)
                if abs(p2 - 0.5) > abs(p1 - 0.5):
                    if debug:
                        print(f"[routing] fallback wins: p2={p2:.3f} > p1={p1:.3f}")
                    fracture_data = fracture_data_2
                    body_part     = second_part

    routing_info = {
        "body_part":      body_part,
        "part_confidence": primary_conf,
        "used_fallback":  primary_conf < 0.65,
        "all_probs":      {labels[i]: float(raw_parts[i]) for i in range(len(labels))},
    }

    return body_part, fracture_data, routing_info


def predict(img_path, model="Parts", debug=False):
    if _get_tf() is None:
        return f"TensorFlow unavailable: {TF_IMPORT_ERROR}"

    if model == "Parts":
        body_part, _, _ = predict_parts_with_probs(img_path, debug=debug)
        if body_part is None:
            return "Body part model not available"
        return body_part

    return predict_fracture(img_path, model, debug=debug)