"""Extra robustness experiment: does the detector generalise to an UNSEEN dataset?

Trains EfficientNetB0 (frozen ImageNet backbone + new head, same pipeline as the main
model, stage 1 only to keep it fast) on ONE source dataset and tests it on ALL images of
the OTHER source dataset. It shows whether the model learned "fire" in general or
cues specific to one dataset (e.g. the stick piles in UAVs-FFDB).

Run:  python scripts/cross_dataset_experiment.py
Output: outputs/evaluation/cross_dataset_results.json
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src import config as C  # noqa: E402
from src.model_evaluation import compute_metrics  # noqa: E402
from src.model_training import build_model, load_split_arrays, make_augmenter, make_dataset, predict_probs  # noqa: E402

ARCH = "EfficientNetB0"


def run(df, X, train_src, test_src):
    import keras
    keras.utils.set_random_seed(C.SEED)
    y = df.label.values
    src = df.source.values
    tr = (src == train_src) & (df.split.values == "train")
    va = (src == train_src) & (df.split.values == "val")
    te = src == test_src                      # every image of the other dataset
    n_pos, n_neg = y[tr].sum(), (1 - y[tr]).sum()
    cw = {0: len(y[tr]) / (2 * n_neg), 1: len(y[tr]) / (2 * n_pos)}
    model, _, _ = build_model(ARCH)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(make_dataset(X[tr], y[tr], ARCH, True, make_augmenter()),
              validation_data=make_dataset(X[va], y[va], ARCH, False), epochs=6, class_weight=cw, verbose=2,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)])
    m_in = compute_metrics(y[(src == train_src) & (df.split.values == "test")],
                           predict_probs(model, X[(src == train_src) & (df.split.values == "test")], ARCH))
    m_out = compute_metrics(y[te], predict_probs(model, X[te], ARCH))
    for m in (m_in, m_out):
        m.pop("classification_report")
    print(f"train {train_src}: same-dataset test acc {m_in['accuracy']:.4f} | {test_src} acc {m_out['accuracy']:.4f}")
    return {"train_on": train_src, "test_on": test_src, "same_dataset_test": m_in, "other_dataset_all_images": m_out}


def main():
    df, X = load_split_arrays()
    res = [run(df, X, "DeepFire", "UAVs-FFDB"), run(df, X, "UAVs-FFDB", "DeepFire")]
    out = C.OUTPUTS_DIR / "evaluation" / "cross_dataset_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"architecture": ARCH, "note": "stage-1 (frozen backbone) training only; "
               "other-dataset scores use every image of that dataset", "results": res}, open(out, "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
