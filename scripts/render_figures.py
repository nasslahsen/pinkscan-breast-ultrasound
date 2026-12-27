"""Render two figures of the documentation from the shipped model and the test images.

Writes light and dark versions to docs/images/: steps (one scan, its Grad-CAM map and the result)
and wall (the 57 test images, sorted by the model's answer). Download the dataset first:

  uv run python scripts/download_data.py
  uv run --group docs python scripts/render_figures.py
"""

import argparse
import base64
import csv
import io
import sys
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pinkscan.config import SAMPLES_DIR, TEST_PREDICTIONS_PATH  # noqa: E402
from pinkscan.core.evaluation import load_evaluation  # noqa: E402
from pinkscan.core.gradcam import compute_gradcam, overlay  # noqa: E402
from pinkscan.core.imaging import load_image_file  # noqa: E402
from pinkscan.core.inference import load_model, predict  # noqa: E402

IMAGES_DIR = ROOT / "docs" / "images"
SAMPLE = "malignant_02.png"
PINK_SCALE = ([0.0, 0.5, 1.0], [(69, 2, 31), (224, 16, 111), (255, 227, 239)])


def data_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"


def tinted(image: Image.Image) -> Image.Image:
    """The scan from dark to light pink instead of black to white."""
    grey = np.asarray(image.convert("L")) / 255
    stops, colours = PINK_SCALE
    channels = [np.interp(grey, stops, [c[i] for c in colours]) for i in range(3)]
    return Image.fromarray(np.stack(channels, axis=-1).astype(np.uint8))


def read_steps(threshold: float) -> dict:
    model = load_model()
    image = load_image_file(SAMPLES_DIR / SAMPLE)
    result = predict(model, image, threshold)
    cam = compute_gradcam(model, image, result.label)
    return {
        "scan": data_uri(image),
        "cells": (colormaps["turbo"](cam.reshape(-1))[:, :3] * 255).round().astype(int).tolist(),
        "overlay": data_uri(overlay(image, cam)),
        "result": f"{result.label.capitalize()}, {result.score:.2f}",
    }


def read_wall(data_dir: Path, threshold: float) -> list[list[str]]:
    """The test images called benign, then those called malignant, each with its errors last."""
    with TEST_PREDICTIONS_PATH.open(newline="") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: float(row["score"]))
    sides = [[], []]
    for row in rows:
        sides[float(row["score"]) >= threshold].append(row)
    sides[0].sort(key=lambda row: row["label"] == "malignant")
    sides[1].sort(key=lambda row: row["label"] == "benign")
    wall = []
    for side in sides:
        wall.append([])
        for row in side:
            image = load_image_file(data_dir / row["file"]).convert("RGB")
            image.thumbnail((280, 280))
            wall[-1].append(data_uri(tinted(image) if row["label"] == "malignant" else image))
    return wall


def capture(page, name: str) -> Image.Image:
    shot = page.locator(f"#{name}").screenshot(omit_background=True)
    return Image.open(io.BytesIO(shot)).convert("RGBA")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "curated_busi")
    parser.add_argument("--chromium", help="path to a Chromium executable, if not Playwright's own")
    args = parser.parse_args()

    threshold = load_evaluation()["test"]["threshold"]
    data = {**read_steps(threshold), "wall": read_wall(args.data, threshold)}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chromium)
        page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=1.5)
        page.goto((ROOT / "docs" / "figures.html").as_uri())
        page.evaluate("data => fill(data)", data)
        for theme in ("light", "dark"):
            page.evaluate("theme => { document.body.className = theme; }", theme)
            for name in ("wall", "steps"):
                picture = capture(page, name)
                picture.save(IMAGES_DIR / f"{name}-{theme}.webp", quality=88, method=6)
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
