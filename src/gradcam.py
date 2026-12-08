"""Module 4 - Grad-CAM (Gradient-weighted Class Activation Mapping).

Grad-CAM shows which image regions most increased the score of the PREDICTED class:
  1. take the feature maps A_k of the last convolutional layer,
  2. compute the gradient of the predicted-class score y w.r.t. every A_k,
  3. average the gradients over space -> one weight alpha_k per channel,
  4. heatmap = ReLU(sum_k alpha_k * A_k), normalised to [0, 1],
  5. resize to the image size and overlay it as a colour map.

A highlighted region shows what the model relied on; it does NOT prove the prediction
is correct.

Run demo:  python -m src.gradcam   (writes examples to outputs/gradcam)
"""
from __future__ import annotations

import numpy as np

from src import config as C
from src.fire_detection import load_image, load_model_and_config, predict, preprocess_batch


def compute_gradcam(model, x_pre: np.ndarray, layer_name: str, class_index: int | None = None):
    """x_pre: preprocessed batch of 1 image. Returns (heatmap HxW in [0,1], p_fire).

    The class score is the LOGIT of the sigmoid output (z = w . GAP(A) + b), not the
    probability: when P(fire) is ~1.0 the sigmoid saturates and its gradient is ~0,
    which would give an empty heatmap. For "No Fire" the score is -z.
    """
    import keras
    import tensorflow as tf
    dense = model.get_layer("fire_prob")
    w, b = dense.kernel, dense.bias
    grad_model = keras.Model(model.inputs, [model.get_layer(layer_name).output, model.get_layer("gap").output])
    x = tf.convert_to_tensor(x_pre, dtype=tf.float32)
    with tf.GradientTape() as tape:
        fmap, pooled = grad_model(x, training=False)
        tape.watch(fmap)
        logit = tf.matmul(pooled, w)[:, 0] + b[0]
        p_fire = tf.sigmoid(logit)
        if class_index is None:
            class_index = int(p_fire[0] >= 0.5)
        score = logit if class_index == 1 else -logit
    grads = tape.gradient(score, fmap)
    weights = tf.reduce_mean(grads, axis=(1, 2))                 # alpha_k
    cam = tf.nn.relu(tf.reduce_sum(fmap * weights[:, None, None, :], axis=-1))[0].numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam, float(p_fire[0])


def overlay(image_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    import cv2
    h, w = image_rgb.shape[:2]
    heat = cv2.resize(cam.astype("float32"), (w, h), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8(np.clip((1 - alpha) * image_rgb + alpha * heat, 0, 255))


def explain(image_rgb: np.ndarray, model=None, cfg=None):
    """Full pipeline for the app: returns (prediction dict, heatmap, overlay image)."""
    if model is None or cfg is None:
        model, cfg = load_model_and_config()
    pred = predict(image_rgb, model, cfg)
    x = preprocess_batch(image_rgb[None].astype("float32"), cfg["architecture"])
    cam, _ = compute_gradcam(model, x, cfg["gradcam_layer"], class_index=int(pred["label"] == "Fire"))
    return pred, cam, overlay(image_rgb, cam)


def demo(n_per_class: int = 4):
    """Save Grad-CAM panels for random TEST images of each class (outputs/gradcam)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    out = C.OUTPUTS_DIR / "gradcam"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(C.SPLITS_CSV)
    te = df[df.split == "test"]
    rng = np.random.default_rng(C.SEED)
    model, cfg = load_model_and_config()
    picks = []
    for src in ["DeepFire", "UAVs-FFDB"]:
        for lab in [1, 0]:
            s = te[(te.source == src) & (te.label == lab)]
            picks += list(s.iloc[rng.choice(len(s), min(n_per_class // 2, len(s)), replace=False)].itertuples())
    rows = (len(picks) + 1) // 2
    fig, axes = plt.subplots(rows, 4, figsize=(12, 3.2 * rows), squeeze=False)
    for i, r in enumerate(picks):
        img = load_image(C.ROOT / r.processed_path)
        pred, cam, ov = explain(img, model, cfg)
        a0, a1 = axes[i // 2, (i % 2) * 2], axes[i // 2, (i % 2) * 2 + 1]
        a0.imshow(img); a0.set_title(f"{r.source} | true: {C.CLASS_NAMES[r.label]}", fontsize=9)
        a1.imshow(ov); a1.set_title(f"pred: {pred['label']} ({pred['confidence']:.1%})", fontsize=9)
        a0.axis("off"); a1.axis("off")
    fig.suptitle(f"Grad-CAM - {cfg['architecture']} (held-out test images)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); plt.savefig(out / "gradcam_examples.png", dpi=110); plt.close()
    print("saved", out / "gradcam_examples.png")


if __name__ == "__main__":
    demo()
