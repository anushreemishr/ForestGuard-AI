"""Capture screenshots of the running Streamlit app for the report and slides.

Start the app first (streamlit run app.py --server.port 8501 --server.headless true),
then:  python scripts/take_screenshots.py [chrome_path]
Needs: pip install playwright  (uses an installed Chrome/Chromium).
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://localhost:8501"
chrome = sys.argv[1] if len(sys.argv) > 1 else None


def wait_idle(page, extra=1.5):
    page.wait_for_timeout(800)
    for _ in range(120):
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        time.sleep(0.5)
    page.wait_for_timeout(int(extra * 1000))


with sync_playwright() as p:
    b = p.chromium.launch(executable_path=chrome) if chrome else p.chromium.launch()
    page = b.new_page(viewport={"width": 1440, "height": 1150}, device_scale_factor=1)
    page.goto(URL); wait_idle(page, 3)
    page.screenshot(path=str(OUT / "01_home.png"), full_page=True)
    page.get_by_text("Samples", exact=True).click(); wait_idle(page)
    for sample, shot in [("test_deepfire_fire_2", "02_detection_fire"),
                         ("test_uavsffdb_nofire_1", "03_detection_nofire")]:
        page.get_by_role("button", name=sample).click(); wait_idle(page)
        page.get_by_role("button", name="Run scan").click()
        page.get_by_text("Download heatmap").wait_for(timeout=120000); wait_idle(page, 3)
        page.screenshot(path=str(OUT / f"{shot}.png"), full_page=True)
    b.close()
print("screenshots in", OUT)
