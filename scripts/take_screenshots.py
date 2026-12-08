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


def nav(page, label):
    page.get_by_text(label, exact=True).first.click()
    wait_idle(page)


with sync_playwright() as p:
    b = p.chromium.launch(executable_path=chrome) if chrome else p.chromium.launch()
    page = b.new_page(viewport={"width": 1440, "height": 1150}, device_scale_factor=1)
    page.goto(URL); wait_idle(page, 3)
    page.screenshot(path=str(OUT / "01_home.png"), full_page=True)

    nav(page, "🔥 Fire Detection")
    page.locator('[data-testid="stSelectbox"]').first.click()
    page.get_by_text("test_deepfire_fire_2.jpg", exact=True).click(); wait_idle(page)
    page.get_by_role("button", name="🔍 Detect Fire").click(); wait_idle(page, 4)
    page.screenshot(path=str(OUT / "02_detection_fire.png"), full_page=True)
    page.locator('[data-testid="stSelectbox"]').first.click()
    page.get_by_text("test_uavsffdb_nofire_1.png", exact=True).click(); wait_idle(page)
    page.get_by_role("button", name="🔍 Detect Fire").click(); wait_idle(page, 4)
    page.screenshot(path=str(OUT / "03_detection_nofire.png"), full_page=True)

    nav(page, "🌡️ Environmental Risk")
    inputs = page.locator('[data-testid="stNumberInput"] input')
    for i, v in enumerate(["38", "28", "20", "0"]):
        inputs.nth(i).fill(v)
    page.get_by_role("button", name="🌡️ Assess Risk").click(); wait_idle(page, 2)
    page.screenshot(path=str(OUT / "04_risk_high.png"), full_page=True)

    nav(page, "📊 Model Performance"); wait_idle(page, 3)
    page.screenshot(path=str(OUT / "05_performance.png"), full_page=False)
    nav(page, "ℹ️ About the Project")
    page.screenshot(path=str(OUT / "06_about.png"), full_page=False)
    b.close()
print("screenshots in", OUT)
