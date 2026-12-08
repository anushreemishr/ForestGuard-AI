"""ForestGuard AI - Streamlit dashboard.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src import config as C

st.set_page_config(page_title="ForestGuard AI", page_icon="🌲", layout="wide")

OUT = C.OUTPUTS_DIR
SAMPLES_DIR = C.ROOT / "assets" / "samples"

# --------------------------------------------------------------------------- style
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #1b4332 0%, #2d6a4f 55%, #40916c 100%);
       border-radius: 16px; padding: 28px 32px; margin-bottom: 18px; color: #f1faee;}
.hero h1 {margin: 0; font-size: 2.3rem; letter-spacing: .5px;}
.hero p {margin: 6px 0 0 0; font-size: 1.08rem; opacity: .92;}
.card {background: #16261d; border: 1px solid #24402f; border-radius: 14px; padding: 18px 20px; height: 100%;}
.card h4 {margin-top: 0; color: #95d5b2;}
.metric {background: #16261d; border: 1px solid #24402f; border-radius: 14px; padding: 14px 18px;}
.metric .v {font-size: 1.7rem; font-weight: 700; color: #b7e4c7;}
.metric .l {font-size: .85rem; opacity: .8;}
.result-fire {background: #4a1410; border: 2px solid #e85d04; border-radius: 14px; padding: 18px 22px;}
.result-safe {background: #12321f; border: 2px solid #52b788; border-radius: 14px; padding: 18px 22px;}
.result-fire h2, .result-safe h2 {margin: 0 0 6px 0;}
.risk-Low {background:#12321f; border:2px solid #52b788;}
.risk-Moderate {background:#3d3110; border:2px solid #f4a261;}
.risk-High {background:#4a1410; border:2px solid #e85d04;}
.risk-box {border-radius: 14px; padding: 18px 22px;}
.note {font-size: .86rem; opacity: .8;}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- helpers
def read_json(path: Path):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


@st.cache_resource(show_spinner="Loading the fire detection model ...")
def get_fire_model():
    from src.fire_detection import load_model_and_config
    return load_model_and_config()


def metric_card(col, value, label):
    col.markdown(f'<div class="metric"><div class="v">{value}</div><div class="l">{label}</div></div>',
                 unsafe_allow_html=True)


def show_image(path: Path, caption: str | None = None):
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Figure not generated yet: {path.relative_to(C.ROOT)}")


model_cfg = read_json(C.MODELS_DIR / "model_config.json")
risk_res = read_json(OUT / "environmental" / "risk_model_results.json")
data_sum = read_json(OUT / "dataset_analysis" / "dataset_summary.json")

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🌲 ForestGuard AI")
    st.caption("Intelligent Forest Fire Detection and Environmental Risk Assessment")
    page = st.radio("Navigation", ["🏠 Home", "🔥 Fire Detection", "🌡️ Environmental Risk",
                                   "📊 Model Performance", "ℹ️ About the Project"],
                    label_visibility="collapsed")
    st.divider()
    if model_cfg:
        st.markdown(f"**Image model:** {model_cfg['architecture']}")
        st.markdown(f"**Test accuracy:** {model_cfg['test_metrics']['accuracy']:.2%}")
    if risk_res:
        sel = risk_res["feature_sets"]["weather"]["selected"]
        st.markdown(f"**Risk model:** {sel}")
    st.caption("B.Tech CSE-AI Final-Year Project")


# =========================================================================== HOME
if page == "🏠 Home":
    st.markdown('<div class="hero"><h1>🌲 ForestGuard AI</h1>'
                '<p>Intelligent Forest Fire Detection and Environmental Risk Assessment</p></div>',
                unsafe_allow_html=True)
    st.write("ForestGuard AI combines **deep learning** and **machine learning** to support forest-fire "
             "monitoring. It has two independent modules: one checks an **image** for visible fire, the "
             "other estimates how **fire-conducive the weather conditions** are. A third module explains "
             "the image decision with **Grad-CAM** heatmaps.")
    c1, c2, c3, c4 = st.columns(4)
    if model_cfg:
        metric_card(c1, f"{model_cfg['test_metrics']['accuracy']:.1%}", f"Image test accuracy ({model_cfg['architecture']})")
        metric_card(c2, f"{model_cfg['test_metrics']['recall_fire']:.1%}", "Fire recall on test images")
    if risk_res:
        fs = risk_res["feature_sets"]["weather_fwi"]
        metric_card(c3, f"{fs['models'][fs['selected']]['test']['accuracy']:.1%}", "Risk model test accuracy (weather + FWI)")
    if data_sum:
        metric_card(c4, f"{data_sum['total_images']:,}", "Real forest images used")
    st.write("")
    a, b, c = st.columns(3)
    a.markdown('<div class="card"><h4>🔥 Module A - Fire Detection</h4>Upload a forest image. A fine-tuned '
               'CNN (chosen from 4 compared architectures) classifies it as <b>Fire</b> or <b>No Fire</b> '
               'with a confidence score.</div>', unsafe_allow_html=True)
    b.markdown('<div class="card"><h4>🌡️ Module B - Environmental Risk</h4>Enter temperature, humidity, wind '
               'and rain (optionally the FWI indices). A model trained on the UCI Algerian Forest Fires data '
               'returns a Low / Moderate / High risk category.</div>', unsafe_allow_html=True)
    c.markdown('<div class="card"><h4>🧠 Module C - Explainable AI</h4>Grad-CAM highlights the image regions '
               'that most influenced the CNN\'s decision, so you can see <i>why</i> it predicted fire.'
               '</div>', unsafe_allow_html=True)
    st.write("")
    st.markdown("#### How the system works")
    show_image(C.DOCS_DIR / "architecture.png")
    st.markdown('<p class="note">Image detection and environmental risk are separate tasks. Detecting fire in '
                'an image does not predict future fires, and the risk module does not say where or when a '
                'fire will start.</p>', unsafe_allow_html=True)

# =========================================================================== DETECTION
elif page == "🔥 Fire Detection":
    st.title("🔥 Forest Fire Detection")
    st.write("Upload a forest image (JPG / PNG). The model predicts **Fire** or **No Fire** and shows a "
             "Grad-CAM explanation.")
    try:
        model, cfg = get_fire_model()
    except Exception as e:  # missing model file etc.
        st.error(f"The image model could not be loaded: {e}")
        st.stop()

    left, right = st.columns([1, 1])
    with left:
        up = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "bmp", "webp"])
        samples = sorted(SAMPLES_DIR.glob("*.*")) if SAMPLES_DIR.exists() else []
        choice = None
        if samples:
            choice = st.selectbox("...or try an image from the held-out TEST set",
                                  ["(none)"] + [p.name for p in samples])
    source, name = None, None
    if up is not None:
        source, name = up.getvalue(), up.name
    elif choice and choice != "(none)":
        source, name = (SAMPLES_DIR / choice).read_bytes(), choice

    if source is None:
        st.info("Upload an image or pick a sample to begin.")
        st.stop()

    from src.fire_detection import load_image
    try:
        img = load_image(source)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    with left:
        st.image(source, caption=f"Preview: {name}", use_container_width=True)
        run = st.button("🔍 Detect Fire", type="primary", use_container_width=True)
    if run:
        from src.gradcam import explain
        with st.spinner("Analysing image ..."):
            try:
                pred, cam, ov = explain(img, model, cfg)
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.stop()
        with right:
            css = "result-fire" if pred["label"] == "Fire" else "result-safe"
            icon = "🔥" if pred["label"] == "Fire" else "🌲"
            st.markdown(f'<div class="{css}"><h2>{icon} {pred["label"]}</h2>'
                        f'Confidence: <b>{pred["confidence"]:.1%}</b><br>'
                        f'P(Fire) = {pred["p_fire"]:.4f} &nbsp;|&nbsp; decision threshold {pred["threshold"]}<br>'
                        f'Model: <b>{pred["model"]}</b></div>', unsafe_allow_html=True)
            st.progress(min(max(pred["p_fire"], 0.0), 1.0), text="Probability of fire")
            st.markdown("##### Grad-CAM explanation")
            g1, g2 = st.columns(2)
            g1.image(img, caption="Model input (224x224)", use_container_width=True)
            g2.image(ov, caption="Grad-CAM overlay (red = high influence)", use_container_width=True)
            st.markdown('<p class="note">Grad-CAM shows which regions influenced the prediction. It does not '
                        'prove the prediction is correct. This module detects visible fire in a single image; it '
                        'does not locate the fire on a map or predict spread.</p>', unsafe_allow_html=True)

# =========================================================================== RISK
elif page == "🌡️ Environmental Risk":
    st.title("🌡️ Environmental Fire-Risk Assessment")
    st.write("Enter the weather conditions. A machine-learning model trained on the **UCI Algerian Forest "
             "Fires** dataset estimates how closely they match days on which forest fires occurred.")
    st.warning("Values are entered manually by you. They are **not** live weather or sensor readings.")
    from src.risk_prediction import FEATURE_INFO, FWI, WEATHER, assess_risk
    mode = st.radio("Input level", ["Basic weather (4 inputs)", "Weather + Fire Weather Index components (10 inputs)"],
                    horizontal=True)
    fs = "weather" if mode.startswith("Basic") else "weather_fwi"
    defaults = {"Temperature": 32.0, "RH": 55.0, "Ws": 15.0, "Rain": 0.0,
                "FFMC": 80.0, "DMC": 12.0, "DC": 40.0, "ISI": 4.0, "BUI": 14.0, "FWI": 5.0}
    steps = {"Temperature": 1.0, "RH": 1.0, "Ws": 1.0, "Rain": 0.1}
    vals = {}
    with st.form("risk"):
        cols = st.columns(4)
        for i, f in enumerate(WEATHER):
            vals[f] = cols[i].number_input(f"{FEATURE_INFO[f][0]} ({FEATURE_INFO[f][1]})",
                                           value=defaults[f], step=steps[f], format="%.1f")
        if fs == "weather_fwi":
            st.caption("FWI components come from the Canadian Fire Weather Index system (computed from several "
                       "days of weather by fire agencies).")
            cols = st.columns(6)
            for i, f in enumerate(FWI):
                vals[f] = cols[i].number_input(f"{f}", value=defaults[f], step=0.1, format="%.1f",
                                               help=FEATURE_INFO[f][0])
        submitted = st.form_submit_button("🌡️ Assess Risk", type="primary")
    if submitted:
        try:
            r = assess_risk(vals, fs)
        except ValueError as e:
            st.error(f"Invalid input: {e}")
            st.stop()
        except FileNotFoundError as e:
            st.error(str(e)); st.stop()
        cat = r["risk_category"]
        icon = {"Low": "🟢", "Moderate": "🟠", "High": "🔴"}[cat]
        a, b = st.columns([1, 1.3])
        with a:
            st.markdown(f'<div class="risk-box risk-{cat}"><h2 style="margin:0">{icon} {cat} risk</h2>'
                        f'Probability that conditions resemble a recorded fire day: '
                        f'<b>{r["probability_fire_conditions"]:.1%}</b><br>'
                        f'Model: <b>{r["model"]}</b> (trained ML model, feature set: {fs})</div>',
                        unsafe_allow_html=True)
            st.progress(r["probability_fire_conditions"])
            st.caption("Categories: Low < 33% ≤ Moderate < 66% ≤ High")
            for w in r["warnings"]:
                st.warning(w)
            st.markdown("##### Entered parameters")
            st.dataframe(pd.DataFrame([{"Parameter": FEATURE_INFO[k][0], "Value": v, "Unit": FEATURE_INFO[k][1]}
                                       for k, v in r["inputs"].items()]), hide_index=True, use_container_width=True)
        with b:
            st.markdown("##### Contributing factors")
            rows = [{"Factor": d["name"], "Your value": d["value"], "Median on fire days": d["fire_day_median"],
                     "Median on no-fire days": d["no_fire_day_median"], "Model importance": round(d["importance"], 3),
                     "Points": d["direction"]} for d in r["factors"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.caption("Importance = how much the model relies on the feature overall. 'Points' compares your "
                       "value with the median fire-day and no-fire-day values in the training data.")
        st.markdown('<p class="note">Limitations: trained on 244 days from two regions of Algeria (June-Sept 2012). '
                    'It estimates fire-conducive conditions; it does not forecast where or when a fire will start.</p>',
                    unsafe_allow_html=True)

# =========================================================================== PERFORMANCE
elif page == "📊 Model Performance":
    st.title("📊 Model Performance")
    t1, t2, t3 = st.tabs(["🔥 Image models", "🌡️ Risk models", "🗂️ Dataset analysis"])
    with t1:
        cmp_csv = OUT / "model_comparison" / "model_comparison.csv"
        if not cmp_csv.exists():
            st.info("Model comparison not generated yet.")
        else:
            df = pd.read_csv(cmp_csv)
            if model_cfg:
                st.success(f"Selected model: **{model_cfg['architecture']}**. Selection rule: "
                           f"{model_cfg['selection_rule']}.")
                m = model_cfg["test_metrics"]
                c = st.columns(5)
                for col, (k, l) in zip(c, [("accuracy", "Test accuracy"), ("precision_fire", "Test precision (Fire)"),
                                           ("recall_fire", "Test recall (Fire)"), ("f1_fire", "Test F1 (Fire)"),
                                           ("roc_auc", "Test ROC-AUC")]):
                    metric_card(col, f"{m[k]:.2%}" if k != "roc_auc" else f"{m[k]:.4f}", l)
            st.markdown("##### Comparison of all candidates")
            st.caption("Val = validation split (used for early stopping and model selection). "
                       "Test = independent held-out split, used only for this final report.")
            st.dataframe(df.style.format(precision=4), hide_index=True, use_container_width=True)
            a, b = st.columns(2)
            with a:
                show_image(OUT / "model_comparison" / "test_metrics_comparison.png")
            with b:
                show_image(OUT / "model_comparison" / "speed_vs_f1.png")
            a, b = st.columns([1, 1.4])
            with a:
                st.markdown("##### Confusion matrix (test)")
                show_image(OUT / "evaluation" / "confusion_matrix_test.png")
            with b:
                st.markdown("##### Classification report")
                rep = OUT / "evaluation" / "classification_report_test.txt"
                if rep.exists():
                    st.code(rep.read_text(), language=None)
            st.markdown("##### Training vs validation curves (no test data involved)")
            show_image(OUT / "evaluation" / "training_history_best.png")
            show_image(OUT / "model_comparison" / "training_curves_all.png")
            st.markdown("##### Grad-CAM examples (test images)")
            show_image(OUT / "gradcam" / "gradcam_examples.png")
            cross = read_json(OUT / "evaluation" / "cross_dataset_results.json")
            if cross:
                st.markdown("##### Robustness check: testing on a dataset the model never saw")
                rows = [{"Trained on": r["train_on"], "Own test accuracy": f"{r['same_dataset_test']['accuracy']:.2%}",
                         "Tested on (unseen)": r["test_on"],
                         "Accuracy": f"{r['other_dataset_all_images']['accuracy']:.2%}",
                         "Fire recall": f"{r['other_dataset_all_images']['recall_fire']:.2%}"}
                        for r in cross["results"]]
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                st.caption(f"{cross['architecture']}, frozen-backbone training only. Accuracy falls on an unseen "
                           "dataset, so real-world performance will be lower than the in-dataset test score.")
    with t2:
        if not risk_res:
            st.info("Risk model results not generated yet.")
        else:
            d = risk_res["dataset"]
            st.write(f"UCI Algerian Forest Fires: {d['rows']} days ({d['fire']} fire, {d['not_fire']} not fire). "
                     f"Stratified split: {d['train_rows']} train / {d['test_rows']} test. "
                     "Model chosen by 5-fold cross-validation F1 on the training split.")
            for fs, lab in [("weather", "Basic weather features"), ("weather_fwi", "Weather + FWI features")]:
                r = risk_res["feature_sets"][fs]
                st.markdown(f"##### {lab} - selected: **{r['selected']}**")
                rows = [{"Model": n, "CV accuracy": v["cv_accuracy_mean"], "CV F1": v["cv_f1_mean"],
                         "Test accuracy": v["test"]["accuracy"], "Test precision": v["test"]["precision_fire"],
                         "Test recall": v["test"]["recall_fire"], "Test F1": v["test"]["f1_fire"]}
                        for n, v in r["models"].items()]
                st.dataframe(pd.DataFrame(rows).style.format(precision=4), hide_index=True, use_container_width=True)
                a, b = st.columns(2)
                with a:
                    show_image(OUT / "environmental" / f"confusion_matrix_{fs}.png")
                with b:
                    show_image(OUT / "environmental" / f"feature_importance_{fs}.png")
            show_image(OUT / "environmental" / "feature_distributions.png")
            show_image(OUT / "environmental" / "correlation_matrix.png")
    with t3:
        if data_sum:
            c = st.columns(4)
            metric_card(c[0], f"{data_sum['total_images']:,}", "Images")
            metric_card(c[1], f"{data_sum['fire']:,}", "Fire")
            metric_card(c[2], f"{data_sum['no_fire']:,}", "No Fire")
            metric_card(c[3], f"{data_sum['n_groups']:,}", "Leakage-safe groups")
        a, b = st.columns(2)
        with a:
            show_image(OUT / "dataset_analysis" / "class_distribution.png")
            show_image(OUT / "dataset_analysis" / "split_distribution.png")
        with b:
            show_image(OUT / "dataset_analysis" / "uav_original_classes.png")
            show_image(OUT / "dataset_analysis" / "image_dimensions.png")
        show_image(OUT / "dataset_analysis" / "brightness_distribution.png")
        show_image(OUT / "dataset_analysis" / "sample_images.png")

# =========================================================================== ABOUT
else:
    st.title("ℹ️ About the Project")
    about = C.DOCS_DIR / "about.md"
    if about.exists():
        st.markdown(about.read_text())
    for img, cap in [("workflow.png", "Project workflow"), ("data_flow.png", "Data flow diagram"),
                     ("model_architecture.png", "Model architecture")]:
        if (C.DOCS_DIR / img).exists():
            st.markdown(f"##### {cap}")
            show_image(C.DOCS_DIR / img)
