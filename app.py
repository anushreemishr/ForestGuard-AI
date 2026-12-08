"""ForestGuard AI - Streamlit app: scan a forest image for fire.

Run:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from src import config as C
from src import ui

st.set_page_config(page_title="ForestGuard AI", page_icon=ui.favicon(), layout="wide")

SAMPLES_DIR = C.ROOT / "assets" / "samples"
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]
BATCH_LIMIT = 30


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


@st.cache_data(show_spinner=False, max_entries=256)
def classify(source: bytes) -> dict:
    """Verdict only (no heatmap), used by the batch scan."""
    from src.fire_detection import load_image, predict
    return predict(load_image(source), *get_fire_model())


def batch_scan(files: list[tuple[str, bytes]]) -> None:
    rows = []
    bar = st.progress(0.0, text="Scanning images ...")
    for i, (name, data) in enumerate(files, 1):
        try:
            pred = classify(data)
        except ValueError:      # not a readable image
            pred = None
        except Exception as e:  # missing model file etc.
            st.error(f"The scan failed: {e}")
            st.stop()
        rows.append((name, data, pred))
        bar.progress(i / len(files), text=f"Scanned {i} of {len(files)}")
    bar.empty()
    ui.batch_results(rows)
    table = pd.DataFrame([{"File": n, "Result": p["label"] if p else "Could not read",
                           "Confidence": f"{p['confidence']:.1%}" if p else ""} for n, _, p in rows])
    st.download_button("Download results (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                       "scan_results.csv", "text/csv", use_container_width=True)


ui.inject_css()
ui.header()
left, right = st.container(key="scanner").columns(2, gap="large")

# --------------------------------------------------------------------------- choose an image
source, name = None, None
batch: list[tuple[str, bytes]] = []
with left, st.container(key="input_panel"):
    st.subheader("Image")
    mode = st.segmented_control("Image source", ["Upload", "Batch scan", "Samples", "Camera"], default="Upload", key="mode",
                                label_visibility="collapsed")
    if mode == "Batch scan":
        files = st.file_uploader("Upload several forest images", type=IMAGE_TYPES, accept_multiple_files=True,
                                 key="batch", label_visibility="collapsed")
        if len(files) > BATCH_LIMIT:
            st.warning(f"Only the first {BATCH_LIMIT} images will be scanned.")
        batch = [(f.name, f.getvalue()) for f in files[:BATCH_LIMIT]]
    elif mode == "Samples":
        path = ui.thumbnail_picker(sorted(SAMPLES_DIR.glob("*.*")))
        source, name = path.read_bytes(), path.name
    elif mode == "Camera":
        shot = st.camera_input("Take a photo", label_visibility="collapsed")
        if shot is not None:
            source, name = shot.getvalue(), "camera photo"
    else:
        up = st.file_uploader("Upload a forest image", type=IMAGE_TYPES,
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
    if batch:
        digest = hashlib.sha256(b"".join(hashlib.sha256(d).digest() for _, d in batch)).hexdigest()
    st.button("Run scan", key="run", type="primary", use_container_width=True, disabled=digest is None,
              on_click=st.session_state.__setitem__, args=("scanned", digest))

# --------------------------------------------------------------------------- result
with right, st.container(key="result_panel"):
    st.subheader("Result")
    if digest is None or st.session_state.get("scanned") != digest:
        ready = f"Press Run scan to check {len(batch)} images." if batch else "Press Run scan to check this image."
        ui.empty_result("Ready to scan" if digest else "No image yet",
                        ready if digest else "Add an image, then press Run scan.")
    elif batch:
        batch_scan(batch)
        ui.disclaimer()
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
        ui.disclaimer()

ui.footer()
