"""Module 2 - transfer-learning training of candidate CNNs.

Run one model:   python -m src.model_training --arch EfficientNetB0
Run all models:  python -m src.model_training --all

For every candidate:
  Stage 1  ImageNet backbone frozen, new head (GAP -> Dropout -> Dense sigmoid) trained.
  Stage 2  Top layers of the backbone unfrozen (BatchNorm kept frozen) and fine-tuned
           with a 100x smaller learning rate.
  EarlyStopping + ModelCheckpoint watch the VALIDATION loss. Class weights handle
  the Fire / No Fire imbalance. Augmentation is applied to training batches only.
"""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from src import config as C
from src.fire_detection import ARCH_INFO, preprocess_batch
from src.model_evaluation import compute_metrics

# how many layers (counted from the end of the backbone) to fine-tune in stage 2
FINETUNE_LAYERS = {"EfficientNetB0": 40, "ResNet50": 30, "MobileNetV3Large": 40, "DenseNet121": 40}
BATCH = int(os.environ.get("FG_BATCH", 32))   # e.g. FG_BATCH=16 for ResNet50 on a 4 GB GPU
# FG_JIT=0 turns XLA compilation off: its convolution autotuning can run out of memory on small GPUs
JIT = "auto" if os.environ.get("FG_JIT", "1") != "0" else False
STAGE1_EPOCHS = 8
STAGE2_EPOCHS = 6


def load_split_arrays():
    df = pd.read_csv(C.SPLITS_CSV)
    from PIL import Image
    X = np.stack([np.asarray(Image.open(C.ROOT / p).convert("RGB")) for p in df.processed_path])
    return df, X


def build_model(arch: str):
    import keras
    from keras import layers
    ctor = getattr(keras.applications, arch)
    inputs = keras.Input((C.IMG_SIZE, C.IMG_SIZE, 3), name="image")
    kwargs = dict(include_top=False, weights="imagenet", input_tensor=inputs)
    if arch.startswith("MobileNetV3"):
        kwargs["include_preprocessing"] = True     # MobileNetV3 rescales inside the network
    base = ctor(**kwargs)
    base.trainable = False
    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dropout(0.3, name="dropout")(x)
    out = layers.Dense(1, activation="sigmoid", name="fire_prob")(x)
    model = keras.Model(inputs, out, name=f"ForestGuard_{arch}")
    # the last layer that outputs a 4-D feature map = Grad-CAM target layer
    conv_layer = ARCH_INFO[arch][1] or [l.name for l in model.layers
                                        if len(l.output.shape) == 4][-1]
    n_base_layers = len(model.layers) - 3
    return model, conv_layer, n_base_layers


def make_augmenter():
    import keras
    from keras import layers
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),          # +-18 degrees
        layers.RandomZoom(0.10),
        layers.RandomTranslation(0.05, 0.05),
        layers.RandomBrightness(0.15, value_range=(0, 255)),
    ], name="augmentation")


# Probability that a training image gets a synthetic sun glare (FG_GLARE=0 turns it off).
GLARE_P = float(os.environ.get("FG_GLARE", 0.35))


def add_sun_glare(xb, p: float = GLARE_P):
    """Paint a random sun glare (bright core + warm halo with light rays) on some images.

    Why: a bright yellow sun shining through trees made the model say "Fire" (Grad-CAM pointed
    at the sun), and the training data holds almost no such no-fire scenes. The glare is added
    to fire AND no-fire images with the label unchanged, so glare cannot become a shortcut for
    either class: the model has to learn that a glare alone does not decide fire / no fire.
    xb: float32 batch in [0, 255], shape (n, H, W, 3). Training batches only.
    """
    import tensorflow as tf
    n = tf.shape(xb)[0]
    h, w = xb.shape[1], xb.shape[2]
    yy, xx = tf.meshgrid(tf.range(h, dtype=tf.float32) / h, tf.range(w, dtype=tf.float32) / w, indexing="ij")

    def u(lo, hi):
        return tf.random.uniform((n, 1, 1), lo, hi)
    cx, cy = u(0.15, 0.85), u(0.05, 0.75)                 # sun position
    r = u(0.03, 0.10)                                      # core radius
    halo = r * u(3.0, 6.0)                                 # halo radius
    dx, dy = xx[None] - cx, yy[None] - cy
    d2 = dx * dx + dy * dy
    rays = tf.pow(0.5 + 0.5 * tf.cos(tf.round(u(5.0, 12.0)) * tf.atan2(dy, dx) + u(0.0, 6.2832)), 6.0)
    core = u(0.7, 1.0) * tf.exp(-d2 / (2 * r * r))
    glow = u(0.25, 0.6) * tf.exp(-d2 / (2 * halo * halo)) * (0.55 + 0.45 * rays)
    g = core[..., None] * tf.constant([1.0, 0.98, 0.90]) + glow[..., None] * tf.constant([1.0, 0.84, 0.55])
    g = tf.clip_by_value(g, 0.0, 1.0)
    out = 255.0 - (255.0 - xb) * (1.0 - g)                 # "screen" blend: only brightens
    use = tf.cast(tf.random.uniform((n, 1, 1, 1)) < p, tf.float32)
    return use * out + (1.0 - use) * xb


def make_dataset(X, y, arch, training: bool, augmenter=None, sample_weight=None, idx=None):
    """Batches of (preprocessed image, label).

    Batches are cut from X in a Python generator instead of `from_tensor_slices`, which
    would keep another full copy of the images in memory (too much RAM with ~8,000 images).
    `idx` selects rows of X without copying them; training order is reshuffled every epoch.
    """
    import tensorflow as tf
    module = __import__("keras").applications
    prep = getattr(module, ARCH_INFO[arch][0]).preprocess_input
    idx = np.arange(len(X)) if idx is None else np.asarray(idx)
    labels = np.asarray(y, dtype="float32")
    if len(labels) == len(idx):          # y already given for the selected rows only
        lab_of = dict(zip(idx.tolist(), labels.tolist()))
    else:                                # y given for every row of X
        lab_of = {i: float(labels[i]) for i in idx.tolist()}
    rng = np.random.default_rng(C.SEED)

    def gen():
        order = rng.permutation(idx) if training else idx
        for s in range(0, len(order), BATCH):
            b = np.sort(order[s:s + BATCH]) if not training else order[s:s + BATCH]
            yield X[b], np.array([lab_of[i] for i in b.tolist()], dtype="float32")

    sig = (tf.TensorSpec((None,) + X.shape[1:], tf.uint8), tf.TensorSpec((None,), tf.float32))
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)

    def _map(xb, yb):
        xb = tf.cast(xb, tf.float32)
        if training and augmenter is not None:
            xb = augmenter(xb, training=True)
            xb = tf.clip_by_value(xb, 0.0, 255.0)
            if GLARE_P > 0:
                xb = add_sun_glare(xb)
        return prep(xb), yb
    return ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def predict_probs(model, X, arch):
    out = []
    for i in range(0, len(X), 64):
        out.append(model.predict(preprocess_batch(X[i:i + 64].astype("float32"), arch), verbose=0).ravel())
    return np.concatenate(out)


def train_one(arch: str, df: pd.DataFrame, X: np.ndarray) -> dict:
    import keras
    import tensorflow as tf
    keras.utils.set_random_seed(C.SEED)
    out_dir = C.CANDIDATES_DIR / arch
    out_dir.mkdir(parents=True, exist_ok=True)

    tr, va, te = (df.split == "train").values, (df.split == "val").values, (df.split == "test").values
    y = df.label.values
    n_pos, n_neg = int(y[tr].sum()), int((1 - y[tr]).sum())
    class_weight = {0: len(y[tr]) / (2 * n_neg), 1: len(y[tr]) / (2 * n_pos)}
    print(f"[{arch}] train={tr.sum()} val={va.sum()} test={te.sum()} class_weight={class_weight}")

    model, conv_layer, n_base = build_model(arch)
    aug = make_augmenter()
    ds_tr = make_dataset(X, y, arch, True, aug, idx=np.where(tr)[0])
    ds_va = make_dataset(X, y, arch, False, idx=np.where(va)[0])
    ckpt = str(out_dir / "model.keras")
    metrics = ["accuracy", keras.metrics.Recall(name="recall"), keras.metrics.Precision(name="precision")]

    def callbacks(patience):
        return [keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
                keras.callbacks.ModelCheckpoint(ckpt, monitor="val_loss", save_best_only=True)]

    t0 = time.time()
    # ---- stage 1: frozen backbone
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=metrics,
                  jit_compile=JIT)
    h1 = model.fit(ds_tr, validation_data=ds_va, epochs=STAGE1_EPOCHS, class_weight=class_weight,
                   callbacks=callbacks(2), verbose=2)
    # ---- stage 2: fine-tune the top of the backbone (BatchNorm layers stay frozen)
    base_layers = model.layers[1:n_base]   # layers[0] is the Input
    for layer in base_layers[-FINETUNE_LAYERS[arch]:]:
        if not isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = True
    model.compile(optimizer=keras.optimizers.Adam(1e-5), loss="binary_crossentropy", metrics=metrics,
                  jit_compile=JIT)
    h2 = model.fit(ds_tr, validation_data=ds_va, epochs=STAGE2_EPOCHS, class_weight=class_weight,
                   callbacks=callbacks(2), verbose=2)
    train_time = time.time() - t0

    model.save(ckpt)   # best weights were restored by EarlyStopping
    model = keras.models.load_model(ckpt, compile=False)   # verify reload works

    history = {k: [float(v) for v in h1.history.get(k, [])] + [float(v) for v in h2.history.get(k, [])]
               for k in ["loss", "val_loss", "accuracy", "val_accuracy", "recall", "val_recall"]}

    p_val = predict_probs(model, X[va], arch)
    p_test = predict_probs(model, X[te], arch)
    res = {
        "architecture": arch,
        "gradcam_layer": conv_layer,
        "params": int(model.count_params()),
        "model_size_mb": os.path.getsize(ckpt) / 1e6,
        "train_time_s": train_time,
        "batch_size": BATCH,
        "xla_jit": JIT != False,
        "stage1_epochs": len(h1.history["loss"]),
        "stage2_epochs": len(h2.history["loss"]),
        "history": history,
        "val": compute_metrics(y[va], p_val),
        "test": compute_metrics(y[te], p_test),
        "test_by_source": {s: compute_metrics(y[te][df.source.values[te] == s], p_test[df.source.values[te] == s])
                           for s in sorted(df.source[te].unique())},
    }
    # CPU latency, batch size 1, averaged over 50 images after warm-up
    xs = preprocess_batch(X[va][:55].astype("float32"), arch)
    for i in range(5):
        model(xs[i:i + 1], training=False)
    t = time.time()
    for i in range(5, 55):
        model(xs[i:i + 1], training=False)
    res["inference_ms_per_image"] = (time.time() - t) / 50 * 1000

    pd.DataFrame({"processed_path": df.processed_path[te], "source": df.source[te], "label": y[te],
                  "p_fire": p_test}).to_csv(out_dir / "test_predictions.csv", index=False)
    pd.DataFrame({"processed_path": df.processed_path[va], "source": df.source[va], "label": y[va],
                  "p_fire": p_val}).to_csv(out_dir / "val_predictions.csv", index=False)
    with open(out_dir / "results.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"[{arch}] done in {train_time/60:.1f} min | val acc {res['val']['accuracy']:.4f} "
          f"| TEST acc {res['test']['accuracy']:.4f} f1 {res['test']['f1_fire']:.4f} "
          f"recall {res['test']['recall_fire']:.4f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(ARCH_INFO))
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    archs = list(ARCH_INFO) if a.all else [a.arch]
    df, X = load_split_arrays()
    for arch in archs:
        train_one(arch, df, X)


if __name__ == "__main__":
    main()
