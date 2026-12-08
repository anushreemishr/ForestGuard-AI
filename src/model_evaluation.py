"""Metrics, comparison table, plots and best-model selection.

Run after training:  python -m src.model_evaluation

Model selection uses the VALIDATION split only (fire-class F1, then fire recall,
then speed). The independent test split is only used to REPORT the final numbers,
so the test set never influences which model is chosen.
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from src import config as C


def compute_metrics(y_true, p_fire, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    p_fire = np.asarray(p_fire, dtype=float)
    y_pred = (p_fire >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_fire": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_fire": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_fire": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, p_fire)) if len(set(y_true)) > 1 else None,
        "confusion_matrix": cm.tolist(),   # rows = true [NoFire, Fire], cols = predicted
        "false_negatives_missed_fires": int(cm[1, 0]),
        "false_positives_false_alarms": int(cm[0, 1]),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1], target_names=C.CLASS_NAMES, digits=4, zero_division=0),
    }


def load_all_results() -> list[dict]:
    res = []
    for p in sorted(C.CANDIDATES_DIR.glob("*/results.json")):
        with open(p) as f:
            res.append(json.load(f))
    return res


def select_best(results: list[dict]) -> dict:
    """Among models within 1 percentage point of the best validation fire-F1,
    choose the highest validation fire recall; ties -> faster inference."""
    best_f1 = max(r["val"]["f1_fire"] for r in results)
    short = [r for r in results if r["val"]["f1_fire"] >= best_f1 - 0.01]
    short.sort(key=lambda r: (-r["val"]["recall_fire"], r["inference_ms_per_image"]))
    return short[0]


def comparison_table(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "Model": r["architecture"],
            "Val Acc": r["val"]["accuracy"], "Val F1 (Fire)": r["val"]["f1_fire"],
            "Val Recall (Fire)": r["val"]["recall_fire"],
            "Test Acc": r["test"]["accuracy"], "Test Precision (Fire)": r["test"]["precision_fire"],
            "Test Recall (Fire)": r["test"]["recall_fire"], "Test F1 (Fire)": r["test"]["f1_fire"],
            "Test Macro F1": r["test"]["f1_macro"], "Test ROC-AUC": r["test"]["roc_auc"],
            "Missed fires (test)": r["test"]["false_negatives_missed_fires"],
            "False alarms (test)": r["test"]["false_positives_false_alarms"],
            "Params (M)": r["params"] / 1e6, "Model size (MB)": r["model_size_mb"],
            "Train time (min)": r["train_time_s"] / 60,
            "Inference (ms/img, CPU)": r["inference_ms_per_image"],
        })
    return pd.DataFrame(rows).sort_values("Val F1 (Fire)", ascending=False)


def make_plots(results: list[dict], best: dict, out_cmp, out_eval):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_cmp.mkdir(parents=True, exist_ok=True); out_eval.mkdir(parents=True, exist_ok=True)
    names = [r["architecture"] for r in results]
    x = np.arange(len(names)); w = 0.2
    fig, ax = plt.subplots(figsize=(10, 5))
    for k, (key, lab, col) in enumerate([("accuracy", "Accuracy", "#2e7d32"),
                                         ("precision_fire", "Precision (Fire)", "#1565c0"),
                                         ("recall_fire", "Recall (Fire)", "#d84315"),
                                         ("f1_fire", "F1 (Fire)", "#6a1b9a")]):
        vals = [r["test"][key] for r in results]
        b = ax.bar(x + (k - 1.5) * w, vals, w, label=lab, color=col)
        ax.bar_label(b, fmt="%.3f", fontsize=7, rotation=90, padding=2)
    ax.axhline(0.9, ls="--", color="grey", lw=1); ax.text(-0.45, 0.903, "90% target", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0.85, 1.03)
    ax.set_title("Independent TEST set metrics by model"); ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout(); plt.savefig(out_cmp / "test_metrics_comparison.png", dpi=130); plt.close()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for r in results:
        ax.scatter(r["inference_ms_per_image"], r["test"]["f1_fire"], s=r["model_size_mb"] * 4 + 20, alpha=.7)
        ax.annotate(f'{r["architecture"]}\n{r["model_size_mb"]:.0f} MB', (r["inference_ms_per_image"], r["test"]["f1_fire"]),
                    fontsize=8, xytext=(6, -4), textcoords="offset points")
    ax.set_xlabel("CPU inference time (ms / image)"); ax.set_ylabel("Test F1 (Fire)")
    ax.set_title("Accuracy vs. speed (bubble = model size)"); plt.tight_layout()
    plt.savefig(out_cmp / "speed_vs_f1.png", dpi=130); plt.close()

    # training curves of every model
    fig, axes = plt.subplots(2, len(results), figsize=(4 * len(results), 6.5), squeeze=False)
    for j, r in enumerate(results):
        h = r["history"]
        ep = np.arange(1, len(h["loss"]) + 1)
        axes[0, j].plot(ep, h["accuracy"], label="train"); axes[0, j].plot(ep, h["val_accuracy"], label="validation")
        axes[1, j].plot(ep, h["loss"], label="train"); axes[1, j].plot(ep, h["val_loss"], label="validation")
        for a in axes[:, j]:
            a.axvline(r["stage1_epochs"] + .5, color="grey", ls=":", lw=1)
        axes[0, j].set_title(r["architecture"]); axes[0, j].set_ylabel("Accuracy"); axes[1, j].set_ylabel("Loss")
        axes[1, j].set_xlabel("Epoch (dotted line = start of fine-tuning)"); axes[0, j].legend(fontsize=7)
    plt.suptitle("Training vs validation curves (TRAIN/VAL data only; no test data)")
    plt.tight_layout(); plt.savefig(out_cmp / "training_curves_all.png", dpi=110); plt.close()

    # best model: confusion matrix + curves
    cm = np.array(best["test"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Greens")
    for i in range(2):
        for k in range(2):
            ax.text(k, i, cm[i, k], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, k] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(C.CLASS_NAMES); ax.set_yticks([0, 1]); ax.set_yticklabels(C.CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{best['architecture']} - TEST confusion matrix")
    plt.tight_layout(); plt.savefig(out_eval / "confusion_matrix_test.png", dpi=130); plt.close()
    h = best["history"]; ep = np.arange(1, len(h["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(ep, h["accuracy"], label="train"); axes[0].plot(ep, h["val_accuracy"], label="validation")
    axes[1].plot(ep, h["loss"], label="train"); axes[1].plot(ep, h["val_loss"], label="validation")
    for a, t in zip(axes, ["Accuracy", "Loss"]):
        a.axvline(best["stage1_epochs"] + .5, color="grey", ls=":"); a.set_title(t); a.set_xlabel("Epoch"); a.legend()
    plt.suptitle(f"{best['architecture']} training history"); plt.tight_layout()
    plt.savefig(out_eval / "training_history_best.png", dpi=130); plt.close()


def main():
    results = load_all_results()
    if not results:
        raise SystemExit("No trained candidates found in models/candidates.")
    best = select_best(results)
    table = comparison_table(results)
    out_cmp = C.OUTPUTS_DIR / "model_comparison"; out_eval = C.OUTPUTS_DIR / "evaluation"
    out_cmp.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_cmp / "model_comparison.csv", index=False)
    make_plots(results, best, out_cmp, out_eval)

    arch = best["architecture"]
    shutil.copy(C.CANDIDATES_DIR / arch / "model.keras", C.MODELS_DIR / "best_forest_fire_model.keras")
    cfg = {
        "architecture": arch,
        "input_size": [C.IMG_SIZE, C.IMG_SIZE, 3],
        "class_mapping": {"0": "No Fire", "1": "Fire"},
        "output": "sigmoid probability of class 1 (Fire)",
        "threshold": 0.5,
        "preprocessing": {
            "steps": ["open image", "convert to RGB", f"resize to {C.IMG_SIZE}x{C.IMG_SIZE} (bilinear)",
                      f"keras.applications.{__import__('src.fire_detection', fromlist=['x']).ARCH_INFO[arch][0]}.preprocess_input"],
        },
        "gradcam_layer": best.get("gradcam_layer"),
        "selection_rule": "highest validation fire-recall among models within 1 pp of best validation fire-F1 (test set not used)",
        "val_metrics": {k: v for k, v in best["val"].items() if k != "classification_report"},
        "test_metrics": {k: v for k, v in best["test"].items() if k != "classification_report"},
        "params": best["params"], "model_size_mb": best["model_size_mb"],
        "inference_ms_per_image": best["inference_ms_per_image"],
    }
    with open(C.MODELS_DIR / "model_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    shutil.copy(C.CANDIDATES_DIR / arch / "results.json", out_eval / "best_model_results.json")
    with open(out_eval / "classification_report_test.txt", "w") as f:
        f.write(f"Best model: {arch}\n\nINDEPENDENT TEST SET\n{best['test']['classification_report']}\n")
        for src, m in best.get("test_by_source", {}).items():
            f.write(f"\nTest subset: {src}\n{m['classification_report']}\n")
        f.write(f"\nVALIDATION SET (used for model selection)\n{best['val']['classification_report']}\n")
    with open(out_cmp / "model_comparison_report.md", "w") as f:
        f.write("# Model comparison report\n\n")
        f.write("All candidates were trained on the same training split, early-stopped on the same "
                "validation split, and evaluated once on the same independent test split.\n\n")
        f.write(table.to_markdown(index=False, floatfmt=".4f"))
        f.write(f"\n\n**Selected model: {arch}** - {cfg['selection_rule']}.\n")
    print(table.to_string(index=False))
    print("Selected:", arch)


if __name__ == "__main__":
    main()
