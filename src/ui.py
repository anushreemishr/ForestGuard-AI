"""Look and feel of the dashboard: flat colours, CSS and small HTML helpers."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from urllib.parse import quote

import streamlit as st
from PIL import Image, ImageOps

PINE, EMBER = "#213b31", "#b0431d"


def _treeline() -> str:
    """Flat SVG silhouette of conifers with one small flame, as a CSS url()."""
    heights = [34, 52, 40, 66, 46, 30, 58, 72, 44, 60, 36, 54, 42, 68]
    trees = "".join(
        f'<path fill="{"#2f5444" if i % 2 else "#3d6a55"}" '
        f'd="M{i * 30} 90 L{i * 30 + 20} {90 - h} L{i * 30 + 40} 90Z"/>'
        for i, h in enumerate(heights))
    flame = ('<path fill="#e0672f" d="M231 90c-11-2-15-12-9-21 3-5 8-8 8-17 9 7 15 15 14 24 '
             '3-1 4-4 4-7 8 10 4 20-7 21z"/>')
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="430" height="90">{trees}{flame}</svg>'
    return f'url("data:image/svg+xml,{quote(svg)}")'


CSS = """
<style>
.block-container {padding-top: 1.4rem; max-width: 1120px;}
header[data-testid="stHeader"] {background: transparent;}

.hero {background: %(pine)s %(trees)s no-repeat right bottom; border-radius: 12px;
       padding: 26px 30px 30px; color: #eef1ea;}
.hero h1 {margin: 0; padding: 0; font-size: 2.1rem; color: #fff;}
.hero p {margin: 8px 0 0; max-width: 34rem; color: #c9d6cd;}
@media (max-width: 820px) {.hero {padding-bottom: 96px;}}

/* top navigation: a radio group drawn as tabs */
.st-key-nav, .st-key-nav [data-testid="stRadio"], .st-key-nav [data-testid="stRadio"] > div {width: 100%% !important;}
.st-key-nav [role="radiogroup"] {gap: 1.7rem; border-bottom: 1px solid #b3bcae; width: 100%%;}
.st-key-nav label {margin: 0; padding: 4px 0 9px; border-bottom: 3px solid transparent; cursor: pointer;}
.st-key-nav label > div:first-child {display: none;}
.st-key-nav label:has(input:checked) {border-bottom-color: %(ember)s; color: %(ember)s;}
.st-key-nav label:has(input:checked) p {font-weight: 600;}
.st-key-nav label:has(input:focus-visible) {outline: 2px solid %(ember)s; outline-offset: 2px;}

.metric, .card, .status {background: #eef0ea; border: 1px solid #bcc4b6; border-radius: 10px;}
.metric {padding: 13px 16px; height: 100%%;}
.metric .l {font-size: .85rem; color: #52605a;}
.metric .v {font-size: 1.65rem; font-weight: 600; line-height: 1.35;}
.card {padding: 18px 20px; height: 100%%; border-top: 4px solid var(--tone);}
.card h4 {margin: 0 0 6px; padding: 0; font-size: 1.1rem;}
.status {display: flex; gap: 13px; padding: 15px 18px; border-left: 6px solid var(--tone);}
.status .dot {flex: none; width: 11px; height: 11px; margin-top: 8px; border-radius: 50%%; background: var(--tone);}
.status h3 {margin: 0; padding: 0; font-size: 1.3rem;}
.status div {color: #45544d;}
.fire {--tone: #bd3b1c;} .safe {--tone: #3b7a4b;} .warn {--tone: #b7801c;} .info {--tone: #39657a;}
.note {font-size: .87rem; color: #52605a;}
.status, .metric {margin-bottom: 1rem;}
.metric {height: auto;}

[data-testid="stForm"], [data-testid="stFileUploaderDropzone"] {background: #eef0ea;}
[data-testid="stImage"] img {border-radius: 8px;}
</style>
""" % {"pine": PINE, "ember": EMBER, "trees": _treeline()}


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero() -> None:
    st.markdown('<div class="hero"><h1>ForestGuard AI</h1><p>Check a forest image for fire, and see how '
                'fire-prone the weather is.</p></div>', unsafe_allow_html=True)


def metric_card(col, value, label) -> None:
    col.markdown(f'<div class="metric"><div class="l">{label}</div><div class="v">{value}</div></div>',
                 unsafe_allow_html=True)


def status(tone: str, title: str, body: str) -> None:
    st.markdown(f'<div class="status {tone}"><span class="dot"></span><span><h3>{title}</h3>'
                f'<div>{body}</div></span></div>', unsafe_allow_html=True)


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
    rules = [
        '.st-key-thumbs button {width: 88px; height: 66px; background-size: cover; border: 1px solid #aab3a5;}'
        '.st-key-thumbs button p {font-size: 0;}'
    ]
    with st.container(key="thumbs", horizontal=True):
        for i, p in enumerate(paths):
            st.button(p.stem, key=f"thumb_{i}", help=p.name,
                      on_click=st.session_state.__setitem__, args=(state_key, p.name))
            ring = f"outline: 3px solid {EMBER}; outline-offset: 2px;" if p.name == st.session_state[state_key] else ""
            rules.append(f'.st-key-thumb_{i} button {{background-image: url("{_thumb_uri(str(p))}"); {ring}}}')
    st.markdown(f"<style>{''.join(rules)}</style>", unsafe_allow_html=True)
    return paths[names.index(st.session_state[state_key])]
