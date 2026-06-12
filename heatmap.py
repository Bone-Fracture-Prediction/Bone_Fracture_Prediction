import os

import cv2

from medical_image import load_xray_bgr

_GRADCAM = None
_GRADCAM_CHECKED = False


def _get_gradcam():
    global _GRADCAM, _GRADCAM_CHECKED
    if _GRADCAM_CHECKED:
        return _GRADCAM

    _GRADCAM_CHECKED = True
    try:
        from tf_explain.core.grad_cam import GradCAM
        _GRADCAM = GradCAM
    except Exception:
        _GRADCAM = None
    return _GRADCAM


def _find_grad_cam_layer(model):
    if model is None:
        return None

    def _search(layers):
        for layer in reversed(layers):
            output_shape = getattr(layer, "output_shape", None)
            if output_shape is not None and len(output_shape) == 4:
                return layer.name
            nested = getattr(layer, "layers", None)
            if nested:
                found = _search(nested)
                if found:
                    return found
        return None

    try:
        import tensorflow as tf
        if isinstance(model, tf.keras.Model):
            return _search(model.layers)
    except ImportError:
        pass
    return None


def generate_heatmap(model, img_array, output_path, class_index=0):
    GradCAM = _get_gradcam()
    if GradCAM is None:
        return None

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    data = (img_array, None) if getattr(img_array, "ndim", 0) == 4 else ([img_array], None)
    layer_name = _find_grad_cam_layer(model)
    explainer = GradCAM(layer_name=layer_name) if layer_name else GradCAM()

    try:
        grid = explainer.explain(
            data,
            model,
            class_index=class_index
        )
    except Exception:
        return None

    cv2.imwrite(output_path, grid)
    return output_path


def overlay_heatmap(original_path, heatmap_path, output_path):
    original = load_xray_bgr(original_path)
    heatmap = cv2.imread(heatmap_path)

    if original is None:
        raise ValueError(f"Could not load original image: {original_path}")
    if heatmap is None:
        raise ValueError(f"Could not load heatmap image: {heatmap_path}")

    heatmap = cv2.resize(
        heatmap,
        (original.shape[1], original.shape[0])
    )

    overlay = cv2.addWeighted(
        original,
        0.6,
        heatmap,
        0.4,
        0
    )

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(output_path, overlay)
    return output_path
