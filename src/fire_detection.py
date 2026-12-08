"""Inference helpers for the Fire / No Fire image classifier.

The architecture-specific preprocessing is applied OUTSIDE the saved model and is
selected by name from models/model_config.json, so every model always receives
exactly the preprocessing its ImageNet weights were trained with.
"""
from __future__ import annotations

import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from src import config as C

# architecture -> (keras.applications module name, last conv layer for Grad-CAM)
ARCH_INFO = {
    "EfficientNetB0": ("efficientnet", "top_activation"),
    "ResNet50": ("resnet50", "conv5_block3_out"),
    "MobileNetV3Large": ("mobilenet_v3", None),   # resolved automatically
    "DenseNet121": ("densenet", "relu"),
}

BEST_MODEL_PATH = C.MODELS_DIR / "best_forest_fire_model.keras"
BEST_CONFIG_PATH = C.MODELS_DIR / "model_config.json"


def preprocess_batch(x: np.ndarray, arch: str) -> np.ndarray:
    """Apply the architecture's own `preprocess_input` to a float batch in [0, 255]."""
    import keras
    module = getattr(keras.applications, ARCH_INFO[arch][0])
    return module.preprocess_input(np.array(x, dtype="float32", copy=True))


def load_image(source, size: int = C.IMG_SIZE) -> np.ndarray:
    """Load an image from a path, bytes or file-like object -> RGB uint8 (size, size, 3).

    Raises ValueError with a readable message for unreadable / non-image input.
    """
    try:
        if isinstance(source, (str, Path)):
            im = Image.open(source)
        elif isinstance(source, (bytes, bytearray)):
            im = Image.open(io.BytesIO(source))
        else:
            im = Image.open(source)
        im = im.convert("RGB").resize((size, size), Image.BILINEAR)
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError(f"Could not read the file as an image: {e}") from e
    return np.asarray(im, dtype=np.uint8)


@lru_cache(maxsize=2)
def load_model_and_config(model_path: str = str(BEST_MODEL_PATH),
                          config_path: str = str(BEST_CONFIG_PATH)):
    import keras
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model file not found: {model_path}. Train it with "
                                "`python -m src.model_training --all` first.")
    model = keras.models.load_model(model_path, compile=False)
    with open(config_path) as f:
        cfg = json.load(f)
    return model, cfg


def predict(image_rgb: np.ndarray, model=None, cfg=None) -> dict:
    """Classify one RGB uint8 image (already resized). Returns label + confidence."""
    if model is None or cfg is None:
        model, cfg = load_model_and_config()
    x = preprocess_batch(image_rgb[None].astype("float32"), cfg["architecture"])
    p_fire = float(model.predict(x, verbose=0).ravel()[0])
    thr = float(cfg.get("threshold", 0.5))
    is_fire = p_fire >= thr
    return {
        "label": "Fire" if is_fire else "No Fire",
        "p_fire": p_fire,
        "confidence": p_fire if is_fire else 1.0 - p_fire,
        "threshold": thr,
        "model": cfg["architecture"],
    }
