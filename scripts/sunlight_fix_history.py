"""Record how each fix step changed the sunlit-forest false alarm (MobileNetV3Large).

Stages (each model file is kept, see paths below):
  baseline   trained on UAVs-FFDB + DeepFire only
  ds_subset  + DS hard negatives picked by file name (sunsets, sunrises, ...)
  mined      + DS no-fire images the previous model called fire (hard-negative mining)
  glare      + synthetic sun-glare augmentation
  commons    + real "sunlight through trees" photos from Wikimedia Commons  (final)

For every stage: P(fire) for the user's sunlit-forest photo (assets/user_checks, never used for
training) and the DSX challenge result. DSX results are read from
outputs/evaluation/dsx_challenge_<tag>.json, or computed here when the file is missing.

Run:  python scripts/sunlight_fix_history.py [--stage NAME=MODEL_PATH ...]
Output: outputs/evaluation/sunlight_fix_history.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import keras  # noqa: E402
import numpy as np  # noqa: E402

from src import config as C  # noqa: E402
from src.fire_detection import load_image  # noqa: E402
from src.model_evaluation import compute_metrics  # noqa: E402
from src.model_training import predict_probs  # noqa: E402

ARCH = "MobileNetV3Large"
USER = C.ROOT / "assets" / "user_checks" / "sunlight_forest_nofire.png"
DESC = {"baseline": "UAVs-FFDB + DeepFire only",
        "ds_subset": "+ DS hard negatives picked by file name",
        "mined": "+ DS no-fire images the model called fire (mining)",
        "glare": "+ synthetic sun-glare augmentation",
        "commons": "+ real sunlight-through-trees photos (Wikimedia Commons)"}


def dsx(model):
    d = C.RAW_DIR / "dsx"
    files = [(p, 1) for p in sorted((d / "fire").glob("*.jpg"))] + [(p, 0) for p in sorted((d / "no_fire").glob("*.jpg"))]
    X = np.stack([load_image(p) for p, _ in files])
    return compute_metrics(np.array([l for _, l in files]), predict_probs(model, X, ARCH))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="append", default=[], help="NAME=MODEL_PATH (tag of an existing DSX json is NAME_MobileNetV3Large)")
    ap.add_argument("--record", action="append", default=[],
                    help="NAME=P_USER for a stage whose model file was not kept (DSX read from its json)")
    a = ap.parse_args()
    out = C.OUTPUTS_DIR / "evaluation" / "sunlight_fix_history.json"
    hist = json.loads(out.read_text()) if out.exists() else {}
    for s in a.stage:
        name, path = s.split("=", 1)
        model = keras.models.load_model(path, compile=False)
        p_user = float(predict_probs(model, load_image(USER)[None], ARCH)[0])
        js = C.OUTPUTS_DIR / "evaluation" / f"dsx_challenge_{name}_{ARCH}.json"
        m = json.loads(js.read_text())["metrics"] if js.exists() else dsx(model)
        cm = m["confusion_matrix"]
        hist[name] = {"description": DESC.get(name, name), "user_photo_p_fire": p_user,
                      "user_photo_label": "Fire" if p_user >= 0.5 else "No Fire",
                      "dsx_accuracy": m["accuracy"], "dsx_false_alarms": cm[0][1], "dsx_missed_fires": cm[1][0]}
        print(name, json.dumps(hist[name]))
    for s in a.record:
        name, p = s.split("=", 1)
        m = json.loads((C.OUTPUTS_DIR / "evaluation" / f"dsx_challenge_{name}_{ARCH}.json").read_text())["metrics"]
        cm = m["confusion_matrix"]
        hist[name] = {"description": DESC.get(name, name), "user_photo_p_fire": float(p),
                      "user_photo_label": "Fire" if float(p) >= 0.5 else "No Fire", "model_file_kept": False,
                      "dsx_accuracy": m["accuracy"], "dsx_false_alarms": cm[0][1], "dsx_missed_fires": cm[1][0]}
    hist = {k: hist[k] for k in DESC if k in hist}
    out.write_text(json.dumps(hist, indent=2))


if __name__ == "__main__":
    main()
