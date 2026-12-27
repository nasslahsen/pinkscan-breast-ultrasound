"""Capture the performance figures and the social preview from a real run of the app.

Starts the app on a spare port, drives it in headless Chromium and writes the images to
docs/images/. Needs the optional docs dependency group and a Chromium build:

  uv run --group docs playwright install chromium
  uv run --group docs python scripts/capture_screenshots.py
"""

import argparse
import base64
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from playwright.sync_api import Locator, Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = ROOT / "docs" / "images"
DESKTOP = {"width": 1440, "height": 900}
SAMPLE = "malignant_02.png"


@contextmanager
def running_app(port: int):
    command = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(port)]
    process = subprocess.Popen(
        command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    url = f"http://localhost:{port}"
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"{url}/_stcore/health", timeout=2)
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("the app did not start")
        yield url
    finally:
        process.terminate()
        process.wait(timeout=30)


def settle(page: Page, pause: float = 1.0) -> None:
    """Wait until Streamlit has finished rerunning and the entrance animations are over."""
    time.sleep(0.3)
    page.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=120_000)
    page.wait_for_function(
        "document.querySelectorAll('[data-stale=\"true\"]').length === 0", timeout=120_000
    )
    page.mouse.move(5, 300)
    time.sleep(pause)


def load(page: Page, url: str) -> None:
    page.goto(url)
    page.wait_for_selector(".ps-features", timeout=180_000)
    settle(page, 2)


def open_page(page: Page, index: int) -> None:
    page.locator('[data-testid="stTopNavLink"]').nth(index).click()
    settle(page, 1.5)


def pick_sample(page: Page, sample: str = SAMPLE) -> None:
    """Click the gallery thumbnail named after ``sample``, in either language."""
    files = sorted(path.name for path in (ROOT / "data" / "samples").glob("*.png"))
    page.locator(f".st-key-sample-{files.index(sample)} button").click()
    settle(page)


def run_sample(page: Page, sample: str = SAMPLE) -> None:
    pick_sample(page, sample)
    page.locator(".st-key-ps-run button").click()
    settle(page, 1.5)


def fit_to_content(page: Page) -> None:
    """Grow the viewport to the page height so element screenshots need no scrolling."""
    height = page.evaluate(
        "document.querySelector('[data-testid=stMainBlockContainer]').scrollHeight"
    )
    page.set_viewport_size({"width": page.viewport_size["width"], "height": int(height) + 120})
    settle(page, 0.8)


def save_region(page: Page, first: Locator, last: Locator, name: str, margin: int = 12) -> None:
    top, bottom = first.bounding_box(), last.bounding_box()
    left = min(top["x"], bottom["x"]) - margin
    right = max(top["x"] + top["width"], bottom["x"] + bottom["width"]) + margin
    clip = {
        "x": max(left, 0),
        "y": max(top["y"] - margin, 0),
        "width": right - max(left, 0),
        "height": bottom["y"] + bottom["height"] - top["y"] + 2 * margin,
    }
    page.screenshot(path=IMAGES_DIR / name, clip=clip)


def row_with(page: Page, selector: str) -> Locator:
    return page.locator(f'[data-testid="stHorizontalBlock"]:has({selector})').last


def data_uri(content: bytes, kind: str = "image/png") -> str:
    return f"data:{kind};base64,{base64.b64encode(content).decode()}"


def fetch_image(page: Page, index: int) -> str:
    """The image Streamlit serves at ``index`` on the page, as a data URI."""
    source = page.locator('[data-testid="stImage"] img').nth(index).evaluate("img => img.src")
    response = page.request.get(source)
    return data_uri(response.body(), response.headers["content-type"])


def capture_performance(browser, url: str) -> None:
    """The figures of docs/results.md."""
    page = browser.new_page(viewport=DESKTOP, device_scale_factor=2)
    load(page, url)
    open_page(page, 2)
    fit_to_content(page)
    save_region(
        page,
        page.locator(".ps-section-title").first,
        row_with(page, ".st-key-ps-card-roc"),
        "performance.png",
    )
    save_region(
        page,
        row_with(page, ".st-key-ps-card-auc"),
        row_with(page, ".st-key-ps-card-auc"),
        "training_curves.png",
    )
    page.close()


def capture_social_preview(browser, url: str) -> None:
    """Render docs/header.html, with the Grad-CAM overlay taken from the running app."""
    page = browser.new_page(viewport=DESKTOP)
    load(page, url)
    open_page(page, 1)
    run_sample(page)
    overlay = fetch_image(page, 1)
    page.close()

    page = browser.new_page(viewport={"width": 1280, "height": 640})
    page.goto((ROOT / "docs" / "header.html").as_uri())
    page.evaluate(
        "async (src) => { const i = document.getElementById('gradcam'); i.src = src;"
        " await i.decode(); await document.fonts.ready; }",
        overlay,
    )
    page.screenshot(path=IMAGES_DIR / "social-preview.png", scale="css")
    page.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8599)
    parser.add_argument("--chromium", help="path to a Chromium executable, if not Playwright's own")
    args = parser.parse_args()

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    with running_app(args.port) as url, sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chromium)
        capture_social_preview(browser, url)
        capture_performance(browser, url)
        browser.close()
    print(f"Wrote {sorted(p.name for p in IMAGES_DIR.iterdir())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
