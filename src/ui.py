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
.hero {position: relative; background: #2a3b33 center 55%% / cover no-repeat;}
.hero::before {content: ""; position: absolute; inset: 0; background: rgba(15, 31, 25, .58);}
.hero .wrap {position: relative; text-align: center; padding-top: 66px; padding-bottom: 138px;}
.hero h1 {color: #fff; font-size: 2.9rem; line-height: 1.15; margin: 0; padding: 0;}
.hero p {color: #e3e9e5; font-size: 1.12rem; max-width: 34rem; margin: 14px auto 0;}

/* the scanner is one white card that sits over the lower edge of the photo */
.st-key-scanner {position: relative; z-index: 1; margin-top: -88px; background: #fff; border: 1px solid #d5d6cf;
       border-radius: 10px; padding: 26px 28px 28px; box-shadow: 0 14px 34px rgba(15, 31, 25, .14);}

.st-key-input_panel h3, .st-key-result_panel h3 {padding: 0 0 8px; font-size: 1.1rem;}
[data-testid="stFileUploaderDropzone"] {background: #f4f4f0; border: 1px dashed #9aa49d; border-radius: 4px;
       padding: 22px 18px;}
.preview {margin: 0 0 1rem; background: #14231d; border-radius: 4px; padding: 8px;}
.preview img {display: block; width: 100%%; height: 220px; object-fit: contain;}
.preview figcaption {color: #c3cfc8; font-size: .83rem; padding: 6px 4px 0; overflow-wrap: anywhere;}
.st-key-run button {height: 3rem;}
.st-key-run button p {font-size: 1.02rem; font-weight: 600;}
.empty {margin-bottom: 1rem; min-height: 300px; display: flex; flex-direction: column; align-items: center; justify-content: center;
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

.foot {background: #14231d; color: #aebbb3; margin-top: 56px; font-size: .9rem;}
.foot .wrap {padding-top: 34px; padding-bottom: 34px; text-align: center;}
.disclaimer {text-align: center; font-size: .8rem; color: #6b756f; border-top: 1px solid #e2e3dc; padding-top: 10px;
       margin-bottom: 1rem;}
.tally {display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 12px;}
.tally div {border: 1px solid #d5d6cf; border-top: 4px solid var(--tone, #14231d); border-radius: 4px; padding: 10px 12px;
       font-size: .85rem; color: #5a655f;}
.tally b {display: block; font: 700 1.5rem Archivo, sans-serif; color: #14231d;}
.batch {max-height: 420px; overflow-y: auto; margin-bottom: 1rem;}
.batch .item {display: flex; align-items: center; gap: 12px; padding: 8px 4px; border-bottom: 1px solid #e6e7e0;}
.batch img, .batch .none {flex: none; width: 62px; height: 46px; object-fit: cover; border-radius: 3px;
       background: #e6e7e0;}
.batch .file {flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: .9rem;}
.batch .out {text-align: right; font-size: .82rem; color: #5a655f;}
.batch .out b {display: block; font-size: .95rem; color: var(--tone, #5a655f);}

@media (max-width: 820px) {
  .hero .wrap {padding-top: 40px; padding-bottom: 116px;}
  .hero h1 {font-size: 2rem;}
  .st-key-scanner {padding: 18px 16px 20px;}
}
</style>
""" % {"ember": EMBER}


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def inject_css() -> None:
    _html(CSS)


def header() -> None:
    _html('<div class="band nav"><div class="wrap"><span class="brand"><i></i>ForestGuard AI</span></div></div>')
    _html(f'<div class="band hero" style="background-image:url({_photo("hero.jpg")})"><div class="wrap">'
          '<h1>Forest fire detection from a photograph</h1><p>Add an image and run the scan to see whether it '
          'shows fire, and which parts of it led to that answer.</p></div></div>')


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


def disclaimer() -> None:
    _html('<div class="disclaimer">Results can be wrong.</div>')


def batch_results(rows: list[tuple[str, bytes, dict | None]]) -> None:
    """Totals and one line per image; fire images are listed first."""
    fires = sum(1 for *_, p in rows if p and p["label"] == "Fire")
    clear = sum(1 for *_, p in rows if p and p["label"] != "Fire")
    items = []
    for name, data, pred in sorted(rows, key=lambda r: not (r[2] and r[2]["label"] == "Fire")):
        if pred is None:
            picture, tone, verdict_text, detail = '<span class="none"></span>', "", "Could not read", ""
        else:
            with Image.open(io.BytesIO(data)) as im:
                small = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (124, 92))
            buf = io.BytesIO()
            small.save(buf, "JPEG", quality=75)
            picture = f'<img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}" alt="">'
            fire = pred["label"] == "Fire"
            tone, verdict_text = ("fire", "Fire") if fire else ("safe", "No fire")
            detail = f'{pred["confidence"]:.1%} confidence'
        items.append(f'<div class="item {tone}">{picture}<span class="file" title="{escape(name)}">{escape(name)}</span>'
                     f'<span class="out"><b>{verdict_text}</b>{detail}</span></div>')
    _html(f'<div class="tally"><div><b>{len(rows)}</b>Images</div><div class="fire"><b>{fires}</b>Fire</div>'
          f'<div class="safe"><b>{clear}</b>No fire</div></div><div class="batch">{"".join(items)}</div>')


def footer() -> None:
    _html('<div class="band foot"><div class="wrap">ForestGuard AI</div></div>')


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
