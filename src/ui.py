"""Look and feel of the app: flat colours, CSS and small HTML helpers."""
from __future__ import annotations

import base64
import io
from html import escape
from pathlib import Path
from urllib.parse import quote

import streamlit as st
from PIL import Image, ImageOps

PINE, EMBER = "#213b31", "#b0431d"


def _svg_url(svg: str) -> str:
    return f'url("data:image/svg+xml,{quote(svg)}")'


def _treeline() -> str:
    """Flat SVG silhouette of two rows of conifers with one small flame."""
    def row(heights, colour, offset):
        return "".join(
            f'<path fill="{colour}" d="M{offset + i * 34} 120 L{offset + i * 34 + 22} {120 - h} '
            f'L{offset + i * 34 + 44} 120Z"/>' for i, h in enumerate(heights))
    flame = ('<path fill="#e0672f" d="M300 120c-17-3-23-18-14-32 5-8 12-12 12-26 14 11 23 23 21 37 '
             '5-2 6-6 6-11 12 15 6 30-11 32z"/>'
             '<path fill="#f2b441" d="M302 120c-8-2-11-9-6-17 3-4 6-6 7-12 7 7 14 15 11 22-2 5-6 7-12 7z"/>')
    return _svg_url('<svg xmlns="http://www.w3.org/2000/svg" width="480" height="120">'
                    + row([62, 96, 70, 108, 80, 58, 90, 112, 74, 100, 66, 92, 78, 104], "#2d5142", 0)
                    + row([34, 52, 40, 60, 30, 44, 56, 38, 24, 48, 36, 58, 42], "#44735d", 18)
                    + flame + "</svg>")


# line icon of a picture frame, used in the empty result area
_PICTURE = _svg_url('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" fill="none" stroke="#6c7d72" '
                    'stroke-width="2.4" stroke-linejoin="round"><rect x="5" y="9" width="38" height="30" rx="4"/>'
                    '<path d="M8 36l11-14 8 10 5-6 9 10"/><circle cx="33" cy="18" r="3.5"/></svg>')

CSS = """
<style>
.block-container {padding-top: 1.4rem; max-width: 1080px;}
header[data-testid="stHeader"] {background: transparent;}

.hero {background: %(pine)s %(trees)s no-repeat right bottom; border-radius: 16px;
       padding: 38px 36px 42px; margin-bottom: .4rem;}
.hero h1 {margin: 0; padding: 0; font-size: 2.6rem; color: #fff;}
.hero p {margin: 10px 0 0; max-width: 34rem; color: #c9d6cd; font-size: 1.05rem;}
@media (max-width: 860px) {.hero {padding: 26px 22px 118px;} .hero h1 {font-size: 2rem;}}

.st-key-input_panel, .st-key-result_panel {background: #f1f3ee; border: 1px solid #bcc4b6;
       border-radius: 16px; padding: 20px 22px 22px; min-height: 480px;}
.st-key-input_panel h3, .st-key-result_panel h3 {padding: 0 0 6px; font-size: 1.2rem;}

[data-testid="stFileUploaderDropzone"] {background: #e4e9e0; border: 2px dashed #93a291;
       border-radius: 12px; padding: 22px 18px;}
.preview {margin: 0 0 1rem; background: #213b31; border-radius: 12px; padding: 8px;}
.preview img {display: block; width: 100%%; height: 220px; object-fit: contain;}
.preview figcaption {color: #c9d6cd; font-size: .83rem; padding: 6px 4px 0; overflow-wrap: anywhere;}
.st-key-run button {height: 3.1rem; border-radius: 10px;}
.st-key-run button p {font-size: 1.08rem; font-weight: 600;}

.empty {min-height: 340px; display: flex; flex-direction: column; align-items: center; justify-content: center;
       text-align: center; border: 2px dashed #b3bdae; border-radius: 12px; padding: 24px; color: #52605a;}
.empty i {width: 72px; height: 72px; background: %(picture)s center / contain no-repeat;}
.empty b {color: #1c2a24; font-size: 1.1rem; margin-top: 10px;}

.verdict {margin-bottom: 1rem; border-radius: 12px; padding: 20px 22px; color: #fff; background: var(--tone);}
.verdict .title {font-size: 1.7rem; font-weight: 700; line-height: 1.2;}
.verdict .row {display: flex; justify-content: space-between; margin: 14px 0 6px; font-size: .95rem;}
.verdict .track {height: 10px; border-radius: 5px; background: rgba(0,0,0,.28); overflow: hidden;}
.verdict .track span {display: block; height: 100%%; background: #fff;}
.fire {--tone: #a8381b;} .safe {--tone: #316a42;}
[data-testid="stImage"] img {border-radius: 12px;}

.steps {display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 16px; margin-top: .8rem;}
.steps div {display: flex; gap: 12px; padding: 14px 4px; border-top: 3px solid var(--tone); color: #45544d;
       font-size: .93rem;}
.steps b {display: block; color: #1c2a24; font-size: 1rem;}
.steps em {font-style: normal; font-weight: 700; color: var(--tone);}
.note {font-size: .85rem; color: #52605a; margin-top: .6rem;}
</style>
""" % {"pine": PINE, "trees": _treeline(), "picture": _PICTURE}


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero() -> None:
    st.markdown('<div class="hero"><h1>ForestGuard AI</h1><p>Upload a photo of a forest and find out whether '
                'there is fire in it.</p></div>', unsafe_allow_html=True)


def preview(source: bytes, name: str) -> None:
    """Show the chosen image in a fixed-height frame."""
    with Image.open(io.BytesIO(source)) as im:
        small = ImageOps.exif_transpose(im).convert("RGB")
        small.thumbnail((900, 900))
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=85)
    uri = base64.b64encode(buf.getvalue()).decode()
    st.markdown(f'<figure class="preview"><img src="data:image/jpeg;base64,{uri}" alt="Selected image">'
                f'<figcaption>{escape(name)}</figcaption></figure>', unsafe_allow_html=True)


def empty_result(title: str, body: str) -> None:
    st.markdown(f'<div class="empty"><i></i><b>{title}</b><span>{body}</span></div>', unsafe_allow_html=True)


def verdict(pred: dict) -> None:
    fire = pred["label"] == "Fire"
    st.markdown(f'<div class="verdict {"fire" if fire else "safe"}">'
                f'<div class="title">{"Fire detected" if fire else "No fire detected"}</div>'
                f'<div class="row"><span>Confidence</span><b>{pred["confidence"]:.1%}</b></div>'
                f'<div class="track"><span style="width:{pred["confidence"]:.1%}"></span></div></div>',
                unsafe_allow_html=True)


def steps() -> None:
    items = [("#39657a", "Add an image", "Upload a file, pick a sample or take a photo."),
             ("#b7801c", "Run the scan", "A trained neural network checks it for fire."),
             ("#b0431d", "Read the result", "See the verdict, confidence and heatmap.")]
    html = "".join(f'<div style="--tone:{c}"><em>{i}</em><span><b>{t}</b>{d}</span></div>'
                   for i, (c, t, d) in enumerate(items, 1))
    st.markdown(f'<div class="steps">{html}</div><p class="note">A single image cannot locate a fire on a map or '
                'predict its spread. Do not rely on this tool for emergency decisions.</p>', unsafe_allow_html=True)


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
