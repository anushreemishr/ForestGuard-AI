"""Application tests with Streamlit's headless AppTest runner."""
import pytest
from streamlit.testing.v1 import AppTest

from src import config as C

PAGES = ["Overview", "Detect fire", "Weather risk", "Performance", "About"]


def _app():
    at = AppTest.from_file(str(C.ROOT / "app.py"), default_timeout=120)
    at.run()
    return at


def test_app_starts():
    at = _app()
    assert not at.exception
    assert any("ForestGuard AI" in m.value for m in at.markdown)


@pytest.mark.parametrize("page", PAGES)
def test_navigation(page):
    at = _app()
    at.radio[0].set_value(page).run()
    assert not at.exception


def test_detection_with_sample_image():
    at = _app()
    at.radio[0].set_value("Detect fire").run()
    at.button(key="thumb_0").click().run()
    assert not at.exception
    assert any(("Fire" in m.value and "Confidence" in m.value) for m in at.markdown)


def test_risk_assessment_flow():
    at = _app()
    at.radio[0].set_value("Weather risk").run()
    at.button[0].click().run()     # form submit with default values
    assert not at.exception
    assert any("risk" in m.value and "Probability" in m.value for m in at.markdown)


def test_risk_invalid_input_shows_error():
    at = _app()
    at.radio[0].set_value("Weather risk").run()
    at.number_input[1].set_value(150.0)   # relative humidity cannot exceed 100 %
    at.button[0].click().run()
    assert not at.exception
    assert any("Invalid input" in e.value for e in at.error)
