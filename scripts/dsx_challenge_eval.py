"""Hard-negative challenge test: evaluate a trained fire classifier on DSX.

DSX (Zhong, Liang, He, Yi; Zenodo doi:10.5281/zenodo.24358401, CC BY 4.0) holds 500 images
(250 fire / 250 no fire) chosen to be hard: small or unobvious fires, and fire-like
"confusors" such as sunsets, car lights, red clothing, orange objects and fog.
None of these images is used for training or model selection.

Run:  python scripts/dsx_challenge_eval.py [--model PATH] [--tag NAME]
Output: outputs/evaluation/dsx_challenge_<tag>.json and dsx_false_alarms_<tag>.png
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src import config as C  # noqa: E402
from src.fire_detection import BEST_CONFIG_PATH, BEST_MODEL_PATH, load_image, load_model_and_config  # noqa: E402
from src.model_evaluation import compute_metrics  # noqa: E402
from src.model_training import predict_probs  # noqa: E402

DSX_DIR = C.RAW_DIR / "dsx"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(BEST_MODEL_PATH))
    ap.add_argument("--config", default=str(BEST_CONFIG_PATH))
    ap.add_argument("--tag", default="best")
    ap.add_argument("--arch", help="architecture of --model, if it differs from the one in --config")
    a = ap.parse_args()

    files = [(p, 1) for p in sorted((DSX_DIR / "fire").glob("*.jpg"))] + \
            [(p, 0) for p in sorted((DSX_DIR / "no_fire").glob("*.jpg"))]
    if not files:
        raise SystemExit(f"DSX images not found in {DSX_DIR}")
    X = np.stack([load_image(p) for p, _ in files])
    y = np.array([lab for _, lab in files])

    model, cfg = load_model_and_config(a.model, a.config)
    arch = a.arch or cfg["architecture"]
    p = predict_probs(model, X, arch)
    m = compute_metrics(y, p, cfg.get("threshold", 0.5))

    out = C.OUTPUTS_DIR / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    fa = [(float(p[i]), files[i][0].name) for i in range(len(files)) if y[i] == 0 and p[i] >= cfg.get("threshold", 0.5)]
    fa.sort(reverse=True)
    res = {"dataset": "DSX hard-negative challenge set (Zenodo 10.5281/zenodo.24358401, CC BY 4.0)",
           "model": a.model, "architecture": arch, "tag": a.tag, "metrics": m,
           "false_alarms": [{"file": n, "p_fire": v} for v, n in fa]}
    with open(out / f"dsx_challenge_{a.tag}.json", "w") as f:
        json.dump(res, f, indent=2)

    # contact sheet of the worst false alarms (no-fire images the model called Fire)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    worst = fa[:16]
    if worst:
        cols = 4
        rows = (len(worst) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, (v, n) in zip(axes.ravel(), worst):
            ax.imshow(load_image(DSX_DIR / "no_fire" / n)); ax.set_title(f"{n}  P(fire)={v:.2f}", fontsize=8)
        fig.suptitle(f"DSX false alarms - {arch} ({a.tag})"); fig.tight_layout()
        plt.savefig(out / f"dsx_false_alarms_{a.tag}.png", dpi=90); plt.close()

    cm = m["confusion_matrix"]
    print(f"[{a.tag}] {arch} on DSX: accuracy {m['accuracy']:.2%} | fire recall {m['recall_fire']:.2%} "
          f"| false alarms {cm[0][1]}/250 | missed fires {cm[1][0]}/250")


if __name__ == "__main__":
    main()
