"""ForestGuard AI - Streamlit app: scan a forest image for fire.

Run:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import streamlit as st
from PIL import Image

from src import config as C
from src import ui

st.set_page_config(page_title="ForestGuard AI", page_icon=ui.favicon(), layout="wide")

SAMPLES_DIR = C.ROOT / "assets" / "samples"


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
    return pred, overlay


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


model_cfg = read_json(C.MODELS_DIR / "model_config.json")
data_sum = read_json(C.OUTPUTS_DIR / "dataset_analysis" / "dataset_summary.json")

ui.inject_css()
ui.header()
ui.figures(model_cfg["test_metrics"], data_sum["total_images"])
ui.section("scan", "Scan an image",
           "Add a photo, run the scan, and read the verdict with a heatmap of what the model looked at.")

left, right = st.columns(2, gap="medium")

# --------------------------------------------------------------------------- choose an image
source, name = None, None
with left, st.container(key="input_panel"):
    st.subheader("Image")
    mode = st.segmented_control("Image source", ["Upload", "Samples", "Camera"], default="Upload", key="mode",
                                label_visibility="collapsed")
    if mode == "Samples":
        path = ui.thumbnail_picker(sorted(SAMPLES_DIR.glob("*.*")))
        source, name = path.read_bytes(), path.name
    elif mode == "Camera":
        shot = st.camera_input("Take a photo", label_visibility="collapsed")
        if shot is not None:
            source, name = shot.getvalue(), "camera photo"
    else:
        up = st.file_uploader("Upload a forest image", type=["jpg", "jpeg", "png", "bmp", "webp"],
                              label_visibility="collapsed")
        if up is not None:
            source, name = up.getvalue(), up.name

    readable = False
    if source is not None:
        try:
            with Image.open(io.BytesIO(source)) as im:
                im.verify()
            readable = True
        except Exception:
            st.error("This file could not be read as an image. Choose a JPG, PNG, BMP or WEBP file.")
    if readable and mode != "Camera":
        ui.preview(source, name)

    # A result belongs to one image: it shows only after that image has been scanned.
    digest = hashlib.sha256(source).hexdigest() if readable else None
    st.button("Run scan", key="run", type="primary", use_container_width=True, disabled=not readable,
              on_click=st.session_state.__setitem__, args=("scanned", digest))

# --------------------------------------------------------------------------- result
with right, st.container(key="result_panel"):
    st.subheader("Result")
    if digest is None or st.session_state.get("scanned") != digest:
        ui.empty_result("Ready to scan" if digest else "No image yet",
                        "Press Run scan to check this image." if digest
                        else "Add an image, then press Run scan.")
    else:
        with st.spinner("Scanning image ..."):
            try:
                pred, overlay = analyse(source)
            except Exception as e:  # missing model file etc.
                st.error(f"The scan failed: {e}")
                st.stop()
        ui.verdict(pred)
        st.image(overlay, use_container_width=True)
        st.caption("Heatmap of what the model looked at: red areas influenced the decision most. "
                   "It does not prove the result is correct.")
        buf = io.BytesIO()
        Image.fromarray(overlay).save(buf, "PNG")
        st.download_button("Download heatmap", buf.getvalue(), f"gradcam_{Path(name).stem}.png",
                           "image/png", use_container_width=True)

ui.how_it_works()
ui.test_results(model_cfg)
ui.limits()
ui.footer()
