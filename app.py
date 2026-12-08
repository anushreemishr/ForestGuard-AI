"""ForestGuard AI - Streamlit dashboard.

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src import config as C
from src import ui
from src.ui import metric_card

st.set_page_config(page_title="ForestGuard AI", page_icon="🌲", layout="wide")

OUT = C.OUTPUTS_DIR
SAMPLES_DIR = C.ROOT / "assets" / "samples"

ui.inject_css()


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


@st.cache_data(show_spinner=False, max_entries=32)
def analyse(source: bytes):
    from src.fire_detection import load_image
    from src.gradcam import explain
    img = load_image(source)
    pred, _, overlay = explain(img, *get_fire_model())
    return img, pred, overlay


def show_image(path: Path, caption: str | None = None):
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Figure not generated yet: {path.relative_to(C.ROOT)}")


model_cfg = read_json(C.MODELS_DIR / "model_config.json")
risk_res = read_json(OUT / "environmental" / "risk_model_results.json")
data_sum = read_json(OUT / "dataset_analysis" / "dataset_summary.json")

# --------------------------------------------------------------------------- header
ui.hero()
page = st.radio("Navigation", ["Overview", "Detect fire", "Weather risk", "Performance", "About"],
                horizontal=True, key="nav", label_visibility="collapsed")


# =========================================================================== OVERVIEW
if page == "Overview":
    c1, c2, c3, c4 = st.columns(4)
    if model_cfg:
        metric_card(c1, f"{model_cfg['test_metrics']['accuracy']:.1%}", "Image test accuracy")
        metric_card(c2, f"{model_cfg['test_metrics']['recall_fire']:.1%}", "Fire recall on test images")
    if risk_res:
        fs = risk_res["feature_sets"]["weather_fwi"]
        metric_card(c3, f"{fs['models'][fs['selected']]['test']['accuracy']:.1%}", "Risk accuracy (weather + FWI)")
    if data_sum:
        metric_card(c4, f"{data_sum['total_images']:,}", "Real forest images used")
    st.write("")
    a, b, c = st.columns(3)
    a.markdown('<div class="card fire"><h4>Fire detection</h4>Upload a forest image. A fine-tuned CNN, chosen '
               'from 4 compared architectures, classifies it as <b>Fire</b> or <b>No Fire</b> with a '
               'confidence score.</div>', unsafe_allow_html=True)
    b.markdown('<div class="card warn"><h4>Weather risk</h4>Enter temperature, humidity, wind and rain. A model '
               'trained on the UCI Algerian Forest Fires data returns a Low, Moderate or High risk '
               'category.</div>', unsafe_allow_html=True)
    c.markdown('<div class="card info"><h4>Explainable results</h4>A Grad-CAM heatmap highlights the image '
               'regions that most influenced the decision, so you can see why it predicted fire.</div>',
               unsafe_allow_html=True)
    st.write("")
    st.subheader("How the system works")
    show_image(C.DOCS_DIR / "architecture.png")
    st.markdown('<p class="note">Image detection and weather risk are separate tasks. Detecting fire in an '
                'image does not predict future fires, and the risk module does not say where or when a fire '
                'will start.</p>', unsafe_allow_html=True)

# =========================================================================== DETECTION
elif page == "Detect fire":
    try:
        get_fire_model()
    except Exception as e:  # missing model file etc.
        st.error(f"The image model could not be loaded: {e}")
        st.stop()

    left, right = st.columns([2, 3], gap="large")
    source, name = None, None
    with left:
        samples = sorted(SAMPLES_DIR.glob("*.*"))
        mode = st.segmented_control("Image source", ["Samples", "Upload", "Camera"], default="Samples",
                                    label_visibility="collapsed")
        if mode == "Upload":
            up = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "bmp", "webp"])
            if up is not None:
                source, name = up.getvalue(), up.name
        elif mode == "Camera":
            shot = st.camera_input("Take a photo")
            if shot is not None:
                source, name = shot.getvalue(), "camera photo"
        elif samples:
            st.caption("Test images, never used in training")
            path = ui.thumbnail_picker(samples)
            source, name = path.read_bytes(), path.name

    with right:
        if source is None:
            st.info("Choose a sample, upload an image or take a photo to see the result here.")
            st.stop()
        with st.spinner("Analysing image ..."):
            try:
                img, pred, ov = analyse(source)
            except ValueError as e:
                st.error(str(e))
                st.stop()
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.stop()
        fire = pred["label"] == "Fire"
        ui.status("fire" if fire else "safe", "Fire detected" if fire else "No fire detected",
                  f"Confidence: <b>{pred['confidence']:.1%}</b>")
        g1, g2 = st.columns(2)
        g1.image(source, caption=name, use_container_width=True)
        g2.image(ov, caption="Grad-CAM: red marks high influence", use_container_width=True)
        m1, m2, m3 = st.columns(3)
        metric_card(m1, f"{pred['p_fire']:.1%}", "Probability of fire")
        metric_card(m2, f"{pred['threshold']:.0%}", "Decision threshold")
        metric_card(m3, "224 px", "Model input size")
        st.markdown(f'<p class="note">Model: {pred["model"]}. Grad-CAM shows which regions influenced the '
                    'prediction; it does not prove the prediction is correct. A single image cannot locate a '
                    'fire on a map or predict its spread.</p>', unsafe_allow_html=True)
        buf = io.BytesIO()
        Image.fromarray(ov).save(buf, "PNG")
        st.download_button("Download heatmap", buf.getvalue(), f"gradcam_{Path(name).stem}.png", "image/png")

# =========================================================================== RISK
elif page == "Weather risk":
    st.write("Enter the weather conditions. A machine-learning model trained on the **UCI Algerian Forest "
             "Fires** dataset estimates how closely they match days on which forest fires occurred.")
    st.info("Values are entered manually by you. They are **not** live weather or sensor readings.")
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
        submitted = st.form_submit_button("Assess risk", type="primary")
    if submitted:
        try:
            r = assess_risk(vals, fs)
        except ValueError as e:
            st.error(f"Invalid input: {e}")
            st.stop()
        except FileNotFoundError as e:
            st.error(str(e)); st.stop()
        cat = r["risk_category"]
        a, b = st.columns([1, 1.3])
        with a:
            ui.status({"Low": "safe", "Moderate": "warn", "High": "fire"}[cat], f"{cat} risk",
                      f'Probability that conditions resemble a recorded fire day: '
                      f'<b>{r["probability_fire_conditions"]:.1%}</b><br>Model: {r["model"]}')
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
elif page == "Performance":
    t1, t2, t3 = st.tabs(["Image models", "Risk models", "Dataset"])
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
    about = C.DOCS_DIR / "about.md"
    if about.exists():
        st.markdown(about.read_text())
    for img, cap in [("workflow.png", "Project workflow"), ("data_flow.png", "Data flow diagram"),
                     ("model_architecture.png", "Model architecture")]:
        if (C.DOCS_DIR / img).exists():
            st.markdown(f"##### {cap}")
            show_image(C.DOCS_DIR / img)
