"""Look and feel of the web page: flat colours, CSS and the HTML sections around the scanner."""
from __future__ import annotations

import base64
import io
from functools import lru_cache
from html import escape
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, ImageOps

from src import config as C

EMBER = "#bf4a1f"
PHOTOS = C.ROOT / "assets" / "ui"


def favicon() -> Image.Image:
    """Flat square mark, the same as the one in the navigation bar."""
    im = Image.new("RGB", (64, 64), "#14231d")
    ImageDraw.Draw(im).polygon([(32, 12), (52, 50), (12, 50)], fill=EMBER)
    return im


@lru_cache(maxsize=4)
def _photo(name: str) -> str:
    return "data:image/jpeg;base64," + base64.b64encode((PHOTOS / name).read_bytes()).decode()


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@500;600;700&display=swap');
header[data-testid="stHeader"] {display: none;}
[data-testid="stElementContainer"]:has(style) {display: none;}
[data-testid="stMain"] {overflow-x: hidden; scroll-behavior: smooth;}
.block-container {padding: 0 1.25rem; max-width: 1140px;}

/* full-width bands; .wrap keeps their content aligned with the page column */
.band {width: 100vw; margin-left: calc(50%% - 50vw);}
.wrap {max-width: 1100px; margin: 0 auto; padding: 0 20px;}

.nav {background: #14231d;}
.nav .wrap {display: flex; align-items: center; justify-content: space-between; height: 66px; gap: 16px;}
.brand {display: flex; align-items: center; gap: 10px; color: #fff; font: 700 1.15rem Archivo, sans-serif;}
.brand i {width: 0; height: 0; border-left: 9px solid transparent; border-right: 9px solid transparent;
       border-bottom: 17px solid %(ember)s;}
.nav nav {display: flex; gap: 28px;}
.nav a {color: #c3cfc8 !important; text-decoration: none !important; font-size: .95rem;}
.nav a:hover {color: #fff !important;}

.hero {position: relative; background: #1a120d center 62%% / cover no-repeat;}
.hero::before {content: ""; position: absolute; inset: 0; background: rgba(12, 14, 12, .62);}
.hero .wrap {position: relative; padding-top: 84px; padding-bottom: 84px;}
.hero h1 {color: #fff; font-size: 3.2rem; line-height: 1.1; max-width: 15ch; margin: 0; padding: 0;}
.hero p {color: #e8e4de; font-size: 1.15rem; max-width: 33rem; margin: 18px 0 30px;}
.cta {display: inline-block; background: %(ember)s; color: #fff !important; text-decoration: none !important;
       font-weight: 600; padding: 13px 28px; border-radius: 4px;}
.cta:hover {background: #a63e18;}

.figures {background: #fff; border-bottom: 1px solid #d5d6cf;}
.figures .wrap {display: grid; grid-template-columns: repeat(4, 1fr);}
.figures .wrap div {padding: 24px 22px; border-left: 1px solid #e2e3dc;}
.figures .wrap div:first-child {border-left: 0; padding-left: 0;}
.figures b {display: block; font: 600 2rem Archivo, sans-serif; color: #14231d;}
.figures span {color: #5a655f; font-size: .92rem;}

.section {padding-top: 64px; scroll-margin-top: 10px;}
.section h2 {margin: 0; padding: 0; font-size: 1.85rem;}
.section p {margin: 8px 0 8px; color: #4c5751; max-width: 40rem;}

.st-key-input_panel, .st-key-result_panel {background: #fff; border: 1px solid #d5d6cf; border-radius: 6px;
       padding: 22px 24px 24px; min-height: 480px;}
.st-key-input_panel h3, .st-key-result_panel h3 {padding: 0 0 8px; font-size: 1.1rem;}
[data-testid="stFileUploaderDropzone"] {background: #f4f4f0; border: 1px dashed #9aa49d; border-radius: 4px;
       padding: 22px 18px;}
.preview {margin: 0 0 1rem; background: #14231d; border-radius: 4px; padding: 8px;}
.preview img {display: block; width: 100%%; height: 220px; object-fit: contain;}
.preview figcaption {color: #c3cfc8; font-size: .83rem; padding: 6px 4px 0; overflow-wrap: anywhere;}
.st-key-run button {height: 3rem;}
.st-key-run button p {font-size: 1.02rem; font-weight: 600;}
.empty {min-height: 360px; display: flex; flex-direction: column; align-items: center; justify-content: center;
       text-align: center; background: #f4f4f0; border-radius: 4px; padding: 24px; color: #5a655f;}
.empty b {color: #14231d; font: 600 1.15rem Archivo, sans-serif; margin-bottom: 4px;}
.verdict {margin-bottom: 1rem; border: 1px solid #d5d6cf; border-top: 5px solid var(--tone); border-radius: 4px;
       padding: 18px 20px;}
.verdict .title {font: 700 1.6rem Archivo, sans-serif; color: var(--tone);}
.verdict .row {display: flex; justify-content: space-between; margin: 10px 0 6px; font-size: .95rem;}
.verdict .track {height: 8px; background: #e6e7e0;}
.verdict .track span {display: block; height: 100%%; background: var(--tone);}
.fire {--tone: #b23a17;} .safe {--tone: #2f6b45;}
[data-testid="stImage"] img {border-radius: 4px;}

.split {display: grid; grid-template-columns: 1fr 1fr; gap: 44px; align-items: stretch; margin-top: 18px;}
.split figure {margin: 0;}
.split img {width: 100%%; height: 100%%; min-height: 260px; object-fit: cover; border-radius: 6px;}
.split ol {list-style: none; margin: 0; padding: 0; counter-reset: step;}
.split li {counter-increment: step; display: grid; grid-template-columns: 42px 1fr; padding: 20px 0; margin: 0;
       border-top: 1px solid #c6c8bf;}
.split li::before {content: counter(step); font: 600 1.4rem Archivo, sans-serif; color: %(ember)s;}
.split li b {display: block; font: 600 1.08rem Archivo, sans-serif;}
.split li span {grid-column: 2; color: #4c5751;}

.results {display: grid; grid-template-columns: 3fr 2fr; gap: 24px; margin-top: 18px;}
.sheet {background: #fff; border: 1px solid #d5d6cf; border-radius: 6px; padding: 8px 24px;}
.sheet table {width: 100%%; border-collapse: collapse; margin: 0;}
.sheet th, .sheet td {border: 0 !important; border-bottom: 1px solid #e6e7e0 !important; padding: 13px 4px;
       text-align: right; font-weight: 400;}
.sheet tr:last-child > * {border-bottom: 0 !important;}
.sheet th:first-child, .sheet td:first-child {text-align: left;}
.sheet thead th {color: #5a655f; font-size: .88rem;}
.sheet td.good {color: #2f6b45; font-weight: 700;}
.sheet td.bad {color: #b23a17; font-weight: 700;}

.limits {display: grid; grid-template-columns: repeat(3, 1fr); gap: 24px; margin-top: 18px;}
.limits div {border-left: 3px solid var(--tone); padding: 2px 0 2px 18px; color: #4c5751;}
.limits b {display: block; color: #14231d; font: 600 1.05rem Archivo, sans-serif; margin-bottom: 4px;}

.foot {background: #14231d; color: #aebbb3; margin-top: 72px; font-size: .9rem;}
.foot .wrap {padding-top: 34px; padding-bottom: 34px; display: flex; justify-content: space-between; gap: 24px;
       flex-wrap: wrap;}

@media (max-width: 820px) {
  .nav nav {display: none;}
  .hero .wrap {padding-top: 52px; padding-bottom: 52px;}
  .hero h1 {font-size: 2.2rem;}
  .figures .wrap {grid-template-columns: 1fr 1fr;}
  .figures .wrap div {padding: 18px 12px; border-left: 0;}
  .split, .results, .limits {grid-template-columns: 1fr;}
  .st-key-input_panel, .st-key-result_panel {min-height: 0;}
}
</style>
""" % {"ember": EMBER}


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def inject_css() -> None:
    _html(CSS)


def header() -> None:
    links = "".join(f'<a href="#{a}" target="_self">{t}</a>' for a, t in
                    [("scan", "Scan"), ("how", "How it works"), ("results", "Test results"), ("limits", "Limits")])
    _html(f'<div class="band nav"><div class="wrap"><span class="brand"><i></i>ForestGuard AI</span>'
          f'<nav>{links}</nav></div></div>')
    _html(f'<div class="band hero" style="background-image:url({_photo("hero.jpg")})"><div class="wrap">'
          '<h1>Find fire in a forest photograph</h1><p>A neural network checks your image for visible flames '
          'and shows which parts of the picture led to its answer.</p>'
          '<a class="cta" href="#scan" target="_self">Scan an image</a></div></div>')


def figures(test: dict, total_images: int) -> None:
    items = [(f"{test['accuracy']:.1%}", "Accuracy on test images"),
             (f"{test['recall_fire']:.1%}", "Of fire images caught"),
             (f"{test['n']:,}", "Test images, unseen in training"),
             (f"{total_images:,}", "Real forest images in total")]
    cells = "".join(f"<div><b>{v}</b><span>{label}</span></div>" for v, label in items)
    _html(f'<div class="band figures"><div class="wrap">{cells}</div></div>')


def section(anchor: str, title: str, intro: str) -> None:
    _html(f'<div class="section" id="{anchor}"><h2>{title}</h2><p>{intro}</p></div>')


def preview(source: bytes, name: str) -> None:
    """Show the chosen image in a fixed-height frame."""
    with Image.open(io.BytesIO(source)) as im:
        small = ImageOps.exif_transpose(im).convert("RGB")
        small.thumbnail((900, 900))
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=85)
    uri = base64.b64encode(buf.getvalue()).decode()
    _html(f'<figure class="preview"><img src="data:image/jpeg;base64,{uri}" alt="Selected image">'
          f'<figcaption>{escape(name)}</figcaption></figure>')


def empty_result(title: str, body: str) -> None:
    _html(f'<div class="empty"><b>{title}</b><span>{body}</span></div>')


def verdict(pred: dict) -> None:
    fire = pred["label"] == "Fire"
    _html(f'<div class="verdict {"fire" if fire else "safe"}">'
          f'<div class="title">{"Fire detected" if fire else "No fire detected"}</div>'
          f'<div class="row"><span>Confidence</span><b>{pred["confidence"]:.1%}</b></div>'
          f'<div class="track"><span style="width:{pred["confidence"]:.1%}"></span></div></div>')


def how_it_works() -> None:
    section("how", "How it works", "Each scan takes the same three steps.")
    steps = [("The image is prepared", "It is converted to colour and resized to 224 by 224 pixels."),
             ("The network classifies it", "A fine-tuned MobileNetV3Large estimates the probability of fire. "
                                           "At 50% or more, the verdict is fire."),
             ("The decision is explained", "A Grad-CAM heatmap marks the regions that influenced the verdict most.")]
    items = "".join(f"<li><div><b>{t}</b><span>{d}</span></div></li>" for t, d in steps)
    _html(f'<div class="split"><figure><img src="{_photo("crew.jpg")}" alt="A firefighter working along the '
          f'edge of a low forest fire"></figure><ol>{items}</ol></div>')


def test_results(cfg: dict) -> None:
    test = cfg["test_metrics"]
    (cleared, false_alarm), (missed, caught) = test["confusion_matrix"]
    section("results", "Test results", f"Measured on {test['n']:,} images that were kept out of training and "
                                       "out of model selection.")
    rows = [("Precision for fire", f"{test['precision_fire']:.1%}"), ("Recall for fire", f"{test['recall_fire']:.1%}"),
            ("F1 score for fire", f"{test['f1_fire']:.1%}"), ("ROC-AUC", f"{test['roc_auc']:.4f}"),
            ("Model", cfg["architecture"])]
    scores = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
    _html(f'<div class="results"><div class="sheet"><table><thead><tr><th>Actual image</th><th>Called fire</th>'
          f'<th>Called no fire</th></tr></thead><tbody>'
          f'<tr><td>Fire ({caught + missed})</td><td class="good">{caught}</td><td class="bad">{missed}</td></tr>'
          f'<tr><td>No fire ({cleared + false_alarm})</td><td class="bad">{false_alarm}</td>'
          f'<td class="good">{cleared}</td></tr></tbody></table></div>'
          f'<div class="sheet"><table><tbody>{scores}</tbody></table></div></div>')


def limits() -> None:
    section("limits", "Limits", "Know these before you trust a result.")
    items = [("#bf4a1f", "It can be wrong", "Fires can be missed and bright scenes can raise false alarms. Accuracy "
                                            "is likely to be lower on cameras and places unlike the test images."),
             ("#b4831f", "One image at a time", "It does not locate a fire on a map, follow it over time or predict "
                                                "where it will spread."),
             ("#3d667a", "Not an alarm system", "This is a student project. For a real fire, call your local "
                                                "emergency number.")]
    cells = "".join(f'<div style="--tone:{c}"><b>{t}</b>{d}</div>' for c, t, d in items)
    _html(f'<div class="limits">{cells}</div>')


def footer() -> None:
    _html('<div class="band foot"><div class="wrap"><span>ForestGuard AI. B.Tech CSE-AI final-year project.</span>'
          '<span>Photographs: U.S. Forest Service and USDA, public domain.</span></div></div>')


@st.cache_data(show_spinner=False)
def _thumb_uri(path: str) -> str:
    buf = io.BytesIO()
    with Image.open(path) as im:
        ImageOps.fit(im.convert("RGB"), (176, 132)).save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def thumbnail_picker(paths: list[Path], state_key: str = "sample") -> Path:
    """Grid of clickable image thumbnails. Returns the selected path."""
    names = [p.name for p in paths]
    if st.session_state.get(state_key) not in names:
        st.session_state[state_key] = names[0]
    rules = ['.st-key-thumbs button {width: 94px; height: 66px; background-size: cover; border: 1px solid #aab3a5;}'
             '.st-key-thumbs button p {font-size: 0;}']
    with st.container(key="thumbs", horizontal=True):
        for i, p in enumerate(paths):
            st.button(p.stem, key=f"thumb_{i}", help=p.name,
                      on_click=st.session_state.__setitem__, args=(state_key, p.name))
            ring = f"outline: 3px solid {EMBER}; outline-offset: 2px;" if p.name == st.session_state[state_key] else ""
            rules.append(f'.st-key-thumb_{i} button {{background-image: url("{_thumb_uri(str(p))}"); {ring}}}')
    st.markdown(f"<style>{''.join(rules)}</style>", unsafe_allow_html=True)
    return paths[names.index(st.session_state[state_key])]
