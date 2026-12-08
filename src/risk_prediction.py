"""Module 3 - environmental forest-fire risk assessment (UCI Algerian Forest Fires).

Train:   python -m src.risk_prediction --train

Dataset facts (verified from the CSV, UCI id 547, CC BY 4.0):
  * 244 daily records, June-September 2012, two Algerian regions (122 each).
  * Target "Classes": whether a forest fire occurred that day ('fire' / 'not fire').
  * Weather: Temperature (noon, C), RH (%), Ws (km/h), Rain (mm/day).
  * Canadian Fire Weather Index (FWI) system components: FFMC, DMC, DC, ISI, BUI, FWI.
  * One malformed row (Sidi-Bel Abbes, 14/07/2012) has DC and ISI fused as "14.6 9";
    it is repaired to DC=14.6, ISI=9 (BUI and FWI shift one column to the left).

Two feature sets are trained, because most users only know the basic weather:
  * "weather"      : Temperature, RH, Ws, Rain
  * "weather_fwi"  : weather + FFMC, DMC, DC, ISI, BUI, FWI
Date and region columns are NOT used as features (they would not generalise).

The model outputs P(conditions resemble a recorded fire day). This is mapped to a risk
category (Low < 0.33 <= Moderate < 0.66 <= High). It is NOT a forecast of where or
when a fire will start, and the data come from one country in one summer.
"""
from __future__ import annotations

import argparse
import io
import json

import joblib
import numpy as np
import pandas as pd

from src import config as C

WEATHER = ["Temperature", "RH", "Ws", "Rain"]
FWI = ["FFMC", "DMC", "DC", "ISI", "BUI", "FWI"]
FEATURE_SETS = {"weather": WEATHER, "weather_fwi": WEATHER + FWI}
FEATURE_INFO = {
    "Temperature": ("Temperature at noon", "°C"),
    "RH": ("Relative humidity", "%"),
    "Ws": ("Wind speed", "km/h"),
    "Rain": ("Rainfall (day total)", "mm"),
    "FFMC": ("Fine Fuel Moisture Code", "index"),
    "DMC": ("Duff Moisture Code", "index"),
    "DC": ("Drought Code", "index"),
    "ISI": ("Initial Spread Index", "index"),
    "BUI": ("Buildup Index", "index"),
    "FWI": ("Fire Weather Index", "index"),
}
# physically valid input limits (inputs outside are rejected)
VALID_LIMITS = {"Temperature": (-30, 60), "RH": (0, 100), "Ws": (0, 150), "Rain": (0, 500),
                "FFMC": (0, 101), "DMC": (0, 500), "DC": (0, 1500), "ISI": (0, 100),
                "BUI": (0, 500), "FWI": (0, 200)}
RISK_MODEL_PATH = C.MODELS_DIR / "fire_risk_model.pkl"
PREPROC_PATH = C.MODELS_DIR / "preprocessing_pipeline.pkl"
RISK_REPORT = C.OUTPUTS_DIR / "environmental" / "risk_model_results.json"


# --------------------------------------------------------------------------- data

def load_algerian(path=C.ENV_CSV) -> pd.DataFrame:
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    rows, region = [], None
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if "Region Dataset" in s:
            region = "Bejaia" if "Bejaia" in s else "Sidi-Bel Abbes"
            continue
        if s.lower().startswith("day,"):
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) == 13:     # the known malformed row: "14.6 9" -> two fields
            fused = [i for i, p in enumerate(parts) if " " in p]
            if fused:
                i = fused[0]
                parts = parts[:i] + parts[i].split() + parts[i + 1:]
        if len(parts) != 14:
            raise ValueError(f"Unexpected row: {s}")
        rows.append(parts + [region])
    cols = ["day", "month", "year"] + WEATHER + FWI + ["Classes", "region"]
    df = pd.DataFrame(rows, columns=cols)
    for c in ["day", "month", "year"] + WEATHER + FWI:
        df[c] = pd.to_numeric(df[c])
    df["Classes"] = df["Classes"].str.strip().str.lower()
    df["fire"] = (df["Classes"] == "fire").astype(int)
    return df


# --------------------------------------------------------------------------- training

def candidate_models():
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    def pipe(clf, scale=True):
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        return Pipeline(steps + [("model", clf)])
    return {
        "Logistic Regression (baseline)": pipe(LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Decision Tree": pipe(DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=C.SEED)),
        "Random Forest": pipe(RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                     class_weight="balanced", random_state=C.SEED)),
        "Gradient Boosting": pipe(GradientBoostingClassifier(random_state=C.SEED)),
    }


def train(out_dir=C.OUTPUTS_DIR / "environmental"):
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
    from src.model_evaluation import compute_metrics
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_algerian()
    print(f"Loaded {len(df)} rows; fire={df.fire.sum()} not fire={(1 - df.fire).sum()}; "
          f"missing values={int(df[WEATHER + FWI].isna().sum().sum())}")
    tr, te = train_test_split(df, test_size=0.25, stratify=df.fire, random_state=C.SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=C.SEED)

    results = {"dataset": {"rows": int(len(df)), "fire": int(df.fire.sum()), "not_fire": int((1 - df.fire).sum()),
                           "train_rows": int(len(tr)), "test_rows": int(len(te))},
               "feature_sets": {}}
    final = {}
    for fs_name, feats in FEATURE_SETS.items():
        fs_res = {}
        for name, pipe in candidate_models().items():
            cvr = cross_validate(pipe, tr[feats], tr.fire, cv=cv, scoring=["accuracy", "f1", "recall"])
            fitted = clone(pipe).fit(tr[feats], tr.fire)
            p = fitted.predict_proba(te[feats])[:, 1]
            m = compute_metrics(te.fire.values, p)
            fs_res[name] = {"cv_accuracy_mean": float(cvr["test_accuracy"].mean()),
                            "cv_accuracy_std": float(cvr["test_accuracy"].std()),
                            "cv_f1_mean": float(cvr["test_f1"].mean()),
                            "cv_recall_mean": float(cvr["test_recall"].mean()),
                            "test": {k: v for k, v in m.items()}}
            print(f"[{fs_name}] {name:32s} CV acc {cvr['test_accuracy'].mean():.3f}  "
                  f"CV F1 {cvr['test_f1'].mean():.3f} | TEST acc {m['accuracy']:.3f} F1 {m['f1_fire']:.3f}")
        # select on cross-validation F1 (training data only); prefer Random Forest on ties
        best_name = max(fs_res, key=lambda n: (round(fs_res[n]["cv_f1_mean"], 3), n == "Random Forest"))
        best_pipe = clone(candidate_models()[best_name]).fit(tr[feats], tr.fire)
        importances = permutation_like_importance(best_pipe, feats)
        final[fs_name] = {"pipeline": best_pipe, "features": feats, "model_name": best_name,
                          "importances": importances}
        results["feature_sets"][fs_name] = {"features": feats, "models": fs_res, "selected": best_name,
                                            "selection_rule": "highest 5-fold CV F1 on the training split",
                                            "importances": importances}
        # confusion matrix plot for the selected model
        cm = np.array(fs_res[best_name]["test"]["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4.2, 3.8)); ax.imshow(cm, cmap="Oranges")
        for i in range(2):
            for k in range(2):
                ax.text(k, i, cm[i, k], ha="center", va="center", fontsize=13)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["not fire", "fire"]); ax.set_yticks([0, 1])
        ax.set_yticklabels(["not fire", "fire"]); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{best_name}\n({fs_name}) TEST", fontsize=9); plt.tight_layout()
        plt.savefig(out_dir / f"confusion_matrix_{fs_name}.png", dpi=130); plt.close()
        # importance plot
        imp = pd.Series(importances).sort_values()
        ax = imp.plot(kind="barh", color="#ef6c00", figsize=(6, 0.4 * len(imp) + 1.2))
        ax.set_title(f"Feature importance - {best_name} ({fs_name})"); plt.tight_layout()
        plt.savefig(out_dir / f"feature_importance_{fs_name}.png", dpi=130); plt.close()

    # reference statistics for explanations (training split only)
    ref = {f: {"fire_median": float(tr[tr.fire == 1][f].median()),
               "nofire_median": float(tr[tr.fire == 0][f].median()),
               "min": float(df[f].min()), "max": float(df[f].max())} for f in WEATHER + FWI}
    bundle = {"models": final, "reference": ref, "risk_bins": [0.33, 0.66],
              "dataset": "UCI Algerian Forest Fires (id 547), CC BY 4.0"}
    joblib.dump(bundle, RISK_MODEL_PATH)
    # the fitted preprocessing steps (imputer + scaler) of the default model, saved separately
    joblib.dump(final["weather"]["pipeline"][:-1], PREPROC_PATH)
    results["reference"] = ref
    with open(RISK_REPORT, "w") as f:
        json.dump(results, f, indent=2, default=str)
    eda(df, out_dir)
    return results


def permutation_like_importance(pipe, feats):
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    else:
        imp = np.abs(model.coef_).ravel()
        imp = imp / imp.sum()
    return {f: float(v) for f, v in zip(feats, imp)}


def eda(df, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 5, figsize=(16, 6))
    for ax, f in zip(axes.ravel(), WEATHER + FWI):
        ax.hist(df[df.fire == 0][f], bins=20, alpha=.6, label="not fire", color="#2e7d32")
        ax.hist(df[df.fire == 1][f], bins=20, alpha=.6, label="fire", color="#d84315")
        ax.set_title(f"{f} ({FEATURE_INFO[f][1]})", fontsize=9)
    axes[0, 0].legend(); plt.suptitle("Algerian Forest Fires - feature distributions by class")
    plt.tight_layout(); plt.savefig(out_dir / "feature_distributions.png", dpi=110); plt.close()
    corr = df[WEATHER + FWI + ["fire"]].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6.5)); im = ax.imshow(corr, cmap="RdYlGn_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
    plt.colorbar(im); ax.set_title("Correlation matrix"); plt.tight_layout()
    plt.savefig(out_dir / "correlation_matrix.png", dpi=120); plt.close()
    ct = pd.crosstab(df.region, df.Classes)
    ax = ct.plot(kind="bar", color=["#d84315", "#2e7d32"], figsize=(6, 4)); plt.xticks(rotation=0)
    ax.set_title("Class balance by region"); plt.tight_layout()
    plt.savefig(out_dir / "class_balance.png", dpi=120); plt.close()


# --------------------------------------------------------------------------- inference

_BUNDLE = None


def load_bundle(path=RISK_MODEL_PATH):
    global _BUNDLE
    if _BUNDLE is None:
        if not path.exists():
            raise FileNotFoundError("fire_risk_model.pkl missing - run `python -m src.risk_prediction --train`")
        _BUNDLE = joblib.load(path)
    return _BUNDLE


def validate_inputs(values: dict, feats: list[str]) -> dict:
    clean = {}
    for f in feats:
        if f not in values or values[f] is None or values[f] == "":
            raise ValueError(f"Missing value for {FEATURE_INFO[f][0]} ({f}).")
        try:
            v = float(values[f])
        except (TypeError, ValueError):
            raise ValueError(f"{FEATURE_INFO[f][0]} must be a number, got {values[f]!r}.")
        if not np.isfinite(v):
            raise ValueError(f"{FEATURE_INFO[f][0]} must be a finite number.")
        lo, hi = VALID_LIMITS[f]
        if not lo <= v <= hi:
            raise ValueError(f"{FEATURE_INFO[f][0]} = {v} is outside the valid range {lo} to {hi} {FEATURE_INFO[f][1]}.")
        clean[f] = v
    return clean


def risk_category(p: float, bins=(0.33, 0.66)) -> str:
    return "Low" if p < bins[0] else ("Moderate" if p < bins[1] else "High")


def assess_risk(values: dict, feature_set: str = "weather") -> dict:
    """Return probability, risk category and per-feature explanations."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {feature_set!r}")
    b = load_bundle()
    m = b["models"][feature_set]
    x = validate_inputs(values, m["features"])
    X = pd.DataFrame([x])[m["features"]]
    p = float(m["pipeline"].predict_proba(X)[0, 1])
    factors, warnings = [], []
    for f in m["features"]:
        r = b["reference"][f]
        v = x[f]
        closer_to_fire = abs(v - r["fire_median"]) < abs(v - r["nofire_median"])
        factors.append({"feature": f, "name": FEATURE_INFO[f][0], "unit": FEATURE_INFO[f][1], "value": v,
                        "fire_day_median": r["fire_median"], "no_fire_day_median": r["nofire_median"],
                        "importance": m["importances"][f],
                        "direction": "towards fire days" if closer_to_fire else "towards no-fire days"})
        if not r["min"] <= v <= r["max"]:
            warnings.append(f"{FEATURE_INFO[f][0]} = {v} is outside the training data range "
                            f"({r['min']} to {r['max']}); the prediction is an extrapolation.")
    factors.sort(key=lambda d: -d["importance"])
    return {"probability_fire_conditions": p, "risk_category": risk_category(p, b["risk_bins"]),
            "model": m["model_name"], "feature_set": feature_set, "inputs": x,
            "factors": factors, "warnings": warnings}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    a = ap.parse_args()
    if a.train:
        train()
        print(json.dumps(assess_risk({"Temperature": 36, "RH": 35, "Ws": 18, "Rain": 0}), indent=2)[:800])
