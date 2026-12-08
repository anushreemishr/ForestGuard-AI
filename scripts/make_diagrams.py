"""Generate the project diagrams in docs/ with matplotlib (no extra tools needed).

Run:  python scripts/make_diagrams.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)

COL = {"user": "#264653", "ui": "#2a9d8f", "img": "#e76f51", "env": "#e9c46a", "xai": "#8e5572",
       "data": "#457b9d", "model": "#6a994e", "out": "#3a5a40", "store": "#6c757d"}


def box(ax, x, y, w, h, text, color, fs=9, tc="white"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#1b1b1b", lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc, wrap=True, fontweight="bold")


def arrow(ax, p, q, color="#333", style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=14, color=color, lw=1.4, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


def canvas(w, h, title):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    return fig, ax


def architecture():
    fig, ax = canvas(16, 8.5, "ForestGuard AI - System Architecture")
    box(ax, 1.3, 4.3, 1.8, 1.0, "User", COL["user"], 11)
    box(ax, 4.0, 4.3, 2.4, 1.3, "Streamlit\nInterface\n(app.py)", COL["ui"], 10)
    arrow(ax, (2.2, 4.3), (2.8, 4.3)); arrow(ax, (2.8, 4.0), (2.2, 4.0))
    # image pipeline (top)
    ax.text(10, 7.75, "Image Detection Pipeline (Module A + C)", ha="center", fontsize=11, color=COL["img"], fontweight="bold")
    xs = [6.6, 8.6, 10.6, 12.6, 14.6]
    labels = ["Image\nUpload", "Preprocessing\nRGB, 224x224,\narch. preprocess", "Selected CNN\n(best of 4,\nfine-tuned)",
              "Fire / No Fire\n+ Confidence", "Grad-CAM\nExplanation"]
    for x, l in zip(xs, labels):
        box(ax, x, 6.6, 1.75, 1.3, l, COL["img"] if "Grad" not in l else COL["xai"], 8.5)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, (a + 0.88, 6.6), (b - 0.88, 6.6))
    arrow(ax, (5.2, 4.8), (5.9, 6.1))
    # env pipeline (bottom)
    ax.text(10, 0.55, "Environmental Risk Pipeline (Module B)", ha="center", fontsize=11, color="#b08900", fontweight="bold")
    xs2 = [6.6, 8.6, 10.6, 12.6]
    labels2 = ["Environmental\nInput (T, RH,\nwind, rain, FWI)", "Validation +\nImputer/Scaler\npipeline",
               "ML model\n(Gradient Boosting /\nRandom Forest)", "Risk Category\nLow / Moderate /\nHigh + factors"]
    for x, l in zip(xs2, labels2):
        box(ax, x, 2.0, 1.75, 1.3, l, COL["env"], 8.5, tc="#1b1b1b")
    for a, b in zip(xs2, xs2[1:]):
        arrow(ax, (a + 0.88, 2.0), (b - 0.88, 2.0))
    arrow(ax, (5.2, 3.8), (5.9, 2.5))
    # dashboard
    box(ax, 14.6, 4.3, 1.9, 1.2, "Dashboard\nResults +\nPerformance", COL["out"], 9)
    arrow(ax, (14.6, 5.95), (14.6, 4.9)); arrow(ax, (13.5, 2.3), (14.3, 3.7))
    arrow(ax, (13.65, 4.3), (5.2, 4.3), color="#2a9d8f", ls="--")
    # storage
    box(ax, 8.6, 4.3, 2.4, 0.9, "models/  best_forest_fire_model.keras\nfire_risk_model.pkl", COL["store"], 7.5)
    box(ax, 11.4, 4.3, 2.2, 0.9, "outputs/  metrics,\nplots, Grad-CAM", COL["store"], 7.5)
    arrow(ax, (9.6, 4.75), (10.4, 5.95), ls=":"); arrow(ax, (9.6, 3.85), (10.4, 2.65), ls=":")
    plt.tight_layout(); plt.savefig(DOCS / "architecture.png", dpi=140); plt.close()


def workflow():
    fig, ax = canvas(15, 6.5, "ForestGuard AI - Project Workflow")
    steps = [("1. Dataset research\n& download", COL["data"]), ("2. Inventory, corrupt\n& duplicate checks", COL["data"]),
             ("3. Near-duplicate\ngrouping", COL["data"]), ("4. Group-aware\n70/15/15 split", COL["data"]),
             ("5. EDA &\nresize 224x224", COL["data"])]
    steps2 = [("6. Train 4 CNNs\n(frozen -> fine-tune)", COL["model"]), ("7. Select model on\nVALIDATION metrics", COL["model"]),
              ("8. Evaluate once on\nindependent TEST", COL["model"]), ("9. Grad-CAM\nexplanations", COL["xai"]),
              ("10. Streamlit app\n+ tests + docs", COL["ui"])]
    for i, (t, c) in enumerate(steps):
        box(ax, 1.6 + i * 2.95, 4.6, 2.4, 1.25, t, c, 9)
        if i:
            arrow(ax, (1.6 + (i - 1) * 2.95 + 1.2, 4.6), (1.6 + i * 2.95 - 1.2, 4.6))
    for i, (t, c) in enumerate(steps2):
        x = 1.6 + (4 - i) * 2.95
        box(ax, x, 1.9, 2.4, 1.25, t, c, 9)
        if i:
            arrow(ax, (x + 2.95 - 1.2, 1.9), (x + 1.2, 1.9))
    arrow(ax, (1.6 + 4 * 2.95, 3.95), (1.6 + 4 * 2.95, 2.55))
    ax.text(7.5, 0.45, "Parallel track: UCI Algerian Forest Fires -> cleaning -> 4 ML models (5-fold CV) -> "
            "test evaluation -> risk module", ha="center", fontsize=9.5, style="italic", color="#7a5c00")
    plt.tight_layout(); plt.savefig(DOCS / "workflow.png", dpi=140); plt.close()


def data_flow():
    fig, ax = canvas(15, 7.5, "ForestGuard AI - Data Flow Diagram (Level 1)")
    box(ax, 1.5, 5.6, 2.2, 1.0, "User\n(image)", COL["user"], 9)
    box(ax, 1.5, 1.9, 2.2, 1.0, "User\n(weather values)", COL["user"], 9)
    procs = [(5.0, 5.6, "P1 Validate &\nload image"), (8.3, 5.6, "P2 Preprocess\n(resize, RGB,\npreprocess_input)"),
             (11.6, 5.6, "P3 CNN inference\n+ Grad-CAM")]
    for x, y, t in procs:
        ax.add_patch(plt.Circle((x, y), 1.05, fc=COL["img"], ec="#222")); ax.text(x, y, t, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    procs2 = [(5.0, 1.9, "P4 Validate\nranges"), (8.3, 1.9, "P5 Impute +\nscale"), (11.6, 1.9, "P6 ML risk\nmodel")]
    for x, y, t in procs2:
        ax.add_patch(plt.Circle((x, y), 1.0, fc=COL["env"], ec="#222")); ax.text(x, y, t, ha="center", va="center", color="#1b1b1b", fontsize=8.5, fontweight="bold")
    arrow(ax, (2.6, 5.6), (3.95, 5.6)); arrow(ax, (6.05, 5.6), (7.25, 5.6)); arrow(ax, (9.35, 5.6), (10.55, 5.6))
    arrow(ax, (2.6, 1.9), (4.0, 1.9)); arrow(ax, (6.0, 1.9), (7.3, 1.9)); arrow(ax, (9.3, 1.9), (10.6, 1.9))
    for y, t in [(3.75, "D1 models/best_forest_fire_model.keras + model_config.json"),
                 (3.15, "D2 models/fire_risk_model.pkl + preprocessing_pipeline.pkl")]:
        ax.plot([6.3, 12.9], [y + .22, y + .22], color="#444"); ax.plot([6.3, 12.9], [y - .22, y - .22], color="#444")
        ax.text(9.6, y, t, ha="center", va="center", fontsize=8.5)
    arrow(ax, (11.6, 3.98), (11.6, 4.55), ls=":"); arrow(ax, (11.6, 2.92), (11.6, 2.9 - 0.0), ls=":")
    box(ax, 14.0, 5.6, 1.7, 1.2, "Result:\nlabel,\nconfidence,\nheatmap", COL["out"], 8.5)
    box(ax, 14.0, 1.9, 1.7, 1.2, "Result:\nrisk category,\nprobability,\nfactors", COL["out"], 8.5)
    arrow(ax, (12.65, 5.6), (13.15, 5.6)); arrow(ax, (12.6, 1.9), (13.15, 1.9))
    plt.tight_layout(); plt.savefig(DOCS / "data_flow.png", dpi=140); plt.close()


def model_architecture():
    cfg_path = ROOT / "models" / "model_config.json"
    arch = json.load(open(cfg_path))["architecture"] if cfg_path.exists() else "Selected CNN"
    info = {"EfficientNetB0": "EfficientNetB0 backbone\n(MBConv blocks + squeeze-excitation)\n7x7x1280 feature maps",
            "ResNet50": "ResNet50 backbone\n(residual bottleneck blocks)\n7x7x2048 feature maps",
            "MobileNetV3Large": "MobileNetV3-Large backbone\n(inverted residuals + SE + h-swish)\n7x7x960 feature maps",
            "DenseNet121": "DenseNet121 backbone\n(dense blocks)\n7x7x1024 feature maps"}.get(arch, arch)
    fig, ax = canvas(15, 4.8, f"Fire detection model architecture ({arch}, transfer learning)")
    items = [("Input image\n224 x 224 x 3", COL["data"]), ("Architecture-specific\npreprocess_input", COL["data"]),
             (info + "\nImageNet weights\nstage 1 frozen, stage 2 top\nlayers fine-tuned", COL["model"]),
             ("Global Average\nPooling", COL["img"]), ("Dropout 0.3", COL["img"]),
             ("Dense(1)\nsigmoid\nP(Fire)", COL["img"]), ("Fire if P >= 0.5\nelse No Fire", COL["out"])]
    widths = [1.6, 1.8, 3.4, 1.5, 1.3, 1.4, 1.7]
    x = 0.3
    centers = []
    for (t, c), w in zip(items, widths):
        box(ax, x + w / 2, 2.3, w, 2.2 if w > 3 else 1.4, t, c, 8.3)
        centers.append((x, x + w)); x += w + 0.35
    for (a0, a1), (b0, b1) in zip(centers, centers[1:]):
        arrow(ax, (a1, 2.3), (b0, 2.3))
    ax.text(centers[2][0] + 1.7, 0.75, "Grad-CAM taps the last conv feature maps here", ha="center", fontsize=8.5,
            color=COL["xai"], style="italic")
    plt.tight_layout(); plt.savefig(DOCS / "model_architecture.png", dpi=140); plt.close()


if __name__ == "__main__":
    architecture(); workflow(); data_flow(); model_architecture()
    print("diagrams written to", DOCS)
