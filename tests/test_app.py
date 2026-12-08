"""Application tests with Streamlit's headless AppTest runner."""
from streamlit.testing.v1 import AppTest

from src import config as C


def _app():
    at = AppTest.from_file(str(C.ROOT / "app.py"), default_timeout=120)
    at.run()
    return at


def _shows(at, text):
    return any(text in m.value for m in at.markdown)


def test_app_starts():
    at = _app()
    assert not at.exception
    assert _shows(at, "ForestGuard AI")
    assert at.button(key="run").disabled   # nothing to scan yet


def test_result_only_after_run_scan():
    at = _app()
    at.session_state["sample"] = "test_deepfire_fire_1.jpg"
    at.session_state["mode"] = "Samples"
    at.run()
    assert not at.exception
    assert not _shows(at, 'class="verdict')
    at.button(key="run").click().run()
    assert not at.exception
    assert _shows(at, "Fire detected")

    at.button(key="thumb_2").click().run()   # another image: old result is cleared
    assert not _shows(at, 'class="verdict')
