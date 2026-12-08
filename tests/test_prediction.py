"""Deep-learning model: saving/loading, prediction, confidence, test evaluation, Grad-CAM."""
import json

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.fire_detection import load_image, load_model_and_config, predict, preprocess_batch
from src.gradcam import explain
from src.model_evaluation import compute_metrics


@pytest.fixture(scope="module")
def mc():
    return load_model_and_config()


@pytest.fixture(scope="module")
def test_df():
    df = pd.read_csv(C.SPLITS_CSV)
    te = df[df.split == "test"].reset_index(drop=True)
    if not (C.ROOT / te.processed_path.iloc[0]).exists():
        pytest.skip("processed test images not present (lite package) - run scripts/download_data.py "
                    "and python -m src.data_preprocessing")
    return te


def test_model_and_config_saved():
    assert (C.MODELS_DIR / "best_forest_fire_model.keras").exists()
    cfg = json.load(open(C.MODELS_DIR / "model_config.json"))
    for k in ["architecture", "input_size", "class_mapping", "threshold", "preprocessing", "gradcam_layer"]:
        assert k in cfg
    assert cfg["class_mapping"] == {"0": "No Fire", "1": "Fire"}


def test_model_loads_with_expected_io(mc):
    model, cfg = mc
    assert tuple(model.input_shape[1:]) == (224, 224, 3)
    assert tuple(model.output_shape[1:]) == (1,)


def test_all_candidates_saved_and_reload():
    import keras
    if not any(C.CANDIDATES_DIR.glob("*/model.keras")):
        pytest.skip("candidate model files not included in the lite package")
    for d in sorted(C.CANDIDATES_DIR.iterdir()):
        assert (d / "model.keras").exists() and (d / "results.json").exists()
    m = keras.models.load_model(sorted(C.CANDIDATES_DIR.iterdir())[0] / "model.keras", compile=False)
    assert m.output_shape[-1] == 1


@pytest.mark.parametrize("name", ["test_deepfire_fire_1.jpg", "test_uavsffdb_nofire_1.png"])
def test_single_image_prediction_is_valid(mc, name):
    r = predict(load_image(C.ROOT / "assets" / "samples" / name), *mc)
    assert r["label"] in {"Fire", "No Fire"}
    assert 0.0 <= r["p_fire"] <= 1.0 and 0.5 <= r["confidence"] <= 1.0


def _probs(mc, paths):
    model, cfg = mc
    X = np.stack([load_image(C.ROOT / p) for p in paths]).astype("float32")
    return model.predict(preprocess_batch(X, cfg["architecture"]), verbose=0).ravel()


def test_fire_and_nofire_test_images(mc, test_df):
    """Most held-out fire images -> Fire, most held-out no-fire images -> No Fire."""
    p = _probs(mc, test_df.processed_path)
    y = test_df.label.values
    assert (p[y == 1] >= 0.5).mean() >= 0.85
    assert (p[y == 0] < 0.5).mean() >= 0.85


def test_reported_test_metrics_are_reproducible(mc, test_df):
    """Re-evaluating the saved model gives the numbers stored in model_config.json."""
    _, cfg = mc
    m = compute_metrics(test_df.label.values, _probs(mc, test_df.processed_path))
    assert m["n"] == cfg["test_metrics"]["n"] == 1575    # 507 UAVs-FFDB + DeepFire, 902 DS, 166 Commons
    assert abs(m["accuracy"] - cfg["test_metrics"]["accuracy"]) < 0.004   # <= 2 images (float round-off)


def test_prediction_is_deterministic(mc):
    img = load_image(C.ROOT / "assets" / "samples" / "test_deepfire_nofire_1.jpg")
    assert abs(predict(img, *mc)["p_fire"] - predict(img, *mc)["p_fire"]) < 1e-6


def test_gradcam_output(mc):
    img = load_image(C.ROOT / "assets" / "samples" / "test_uavsffdb_fire_1.png")
    pred, cam, ov = explain(img, *mc)
    assert cam.ndim == 2 and cam.min() >= 0 and cam.max() <= 1.0 + 1e-6
    assert ov.shape == img.shape and ov.dtype == np.uint8
