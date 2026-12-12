"""Capture a README screenshot of the running app.

    streamlit run app.py            # in another terminal
    pip install playwright           # uses your installed Chrome, no browser download
    python scripts/screenshot.py [--url http://localhost:8501] [--example "Cream biscuits (food)"]
"""

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--example", default="Cream biscuits (food)")
    ap.add_argument("--out", default=str(ROOT / "docs" / "screenshot.png"))
    ap.add_argument("--height", type=int, default=2300)
    a = ap.parse_args()

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": a.height}, device_scale_factor=1)
        page.goto(a.url, wait_until="networkidle")
        page.get_by_role("tab", name="🧪 Try an example").click()
        select = page.locator('[data-testid="stSelectbox"]')
        if a.example not in select.inner_text():
            select.click()
            page.locator('[role="option"]', has_text=a.example).first.click()
        page.get_by_role("button", name="Analyze example").click()
        page.get_by_text("Summary.").wait_for(timeout=120_000)
        page.wait_for_timeout(1500)
        page.screenshot(path=a.out)
        browser.close()
    print("saved", a.out)


if __name__ == "__main__":
    main()
