"""Draw the pictures of the website's first page from the shipped model and its test images.

img/<scan>.webp         a sample scan, and <scan>-heat.webp with the evidence in pink
img/<scan>-<step>.webp  what the first, a middle and the last layer of the network give for it
img/wall.webp           the 57 test images in gray, and wall-pink.webp the same in pink
img/app-<part>.webp     parts of the app, and app.webp a whole page of it (with --app only)
data.json               the scores that web/home/home.js shows next to them

Download the dataset first. For the pictures of the app, build the website and serve web/dist:

uv run python scripts/download_data.py
uv run --group docs python scripts/site_pictures.py [--app http://localhost:8787]
"""

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import keras
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pinkscan.config import (  # noqa: E402
    BACKBONE_LAYER,
    RESCALE_LAYER,
    SAMPLES_DIR,
    TEST_PREDICTIONS_PATH,
)
from pinkscan.core.evaluation import load_evaluation  # noqa: E402
from pinkscan.core.gradcam import compute_gradcam  # noqa: E402
from pinkscan.core.imaging import load_image_file, to_model_input  # noqa: E402
from pinkscan.core.inference import load_model, predict  # noqa: E402
from scripts.readme_pictures import RAMP  # noqa: E402

HOME = ROOT / "web" / "home"
IMAGES = HOME / "img"
# Layer -> maps shown per row
STEPS = {"first": ("Conv1_relu", 2), "middle": ("block_6_expand_relu", 3), "last": ("out_relu", 4)}
TILE = 132  # side of one scan on the wall, twice its size on screen
ACROSS = 12


def save(image: Image.Image, name: str, quality: int = 82) -> None:
    image.save(IMAGES / f"{name}.webp", quality=quality, method=6)


def pink(grey: np.ndarray, lift: float | np.ndarray) -> np.ndarray:
    return RAMP[np.clip(grey * 0.95 + lift, 0, 255).astype(np.uint8)]


def heat_picture(scan: Image.Image, cam: np.ndarray) -> Image.Image:
    """The gray scan, turned pink where the network found its evidence."""
    grey = np.asarray(scan.convert("L"))
    smooth = Image.fromarray(cam.astype(np.float32)).resize(scan.size, Image.Resampling.BICUBIC)
    heat = np.clip((np.asarray(smooth) - 0.15) / 0.5, 0, 1)
    share = heat[..., None]
    mixed = grey[..., None] * 0.6 * (1 - share) + pink(grey, 34 * heat) * share
    return Image.fromarray(mixed.astype(np.uint8))


def layer_picture(output: np.ndarray, across: int, side: int = 720) -> Image.Image:
    """The maps with the most contrast, side by side."""
    maps = output.transpose(2, 0, 1)
    low, high = np.percentile(maps, (1, 99), axis=(1, 2), keepdims=True)
    ranked = np.argsort(-maps.std(axis=(1, 2)))[: across**2]
    maps = np.clip((maps - low) / np.maximum(high - low, 1e-6), 0, 1)[ranked]
    gap = 10
    cell = (side - gap * (across - 1)) // across
    canvas = Image.new("RGB", (side, side), (30, 30, 30))
    for index, values in enumerate(maps):
        tile = Image.fromarray((values * 255).astype(np.uint8))
        tile = np.asarray(tile.resize((cell, cell), Image.Resampling.BICUBIC))
        x, y = index % across * (cell + gap), index // across * (cell + gap)
        canvas.paste(Image.fromarray(RAMP[tile]), (x, y))
    return canvas


def draw_samples(model, threshold: float) -> list[dict]:
    backbone = model.get_layer(BACKBONE_LAYER)
    outputs = [backbone.get_layer(layer).output for layer, _ in STEPS.values()]
    layers = keras.Model(backbone.input, outputs)
    samples = []
    for sample in json.loads((SAMPLES_DIR / "samples.json").read_text("utf-8"))["samples"]:
        name = Path(sample["file"]).stem
        scan = load_image_file(SAMPLES_DIR / sample["file"])
        result = predict(model, scan, threshold)
        save(scan.convert("L"), name, 88)
        save(heat_picture(scan, compute_gradcam(model, scan, result.label)), f"{name}-heat", 88)
        batch = model.get_layer(RESCALE_LAYER)(to_model_input(scan)[np.newaxis])
        for output, (step, (_, across)) in zip(
            layers(batch, training=False), STEPS.items(), strict=True
        ):
            save(layer_picture(np.asarray(output)[0], across), f"{name}-{step}", 74)
        samples.append(
            {
                "name": name,
                "label": sample["label"],
                "score": round(result.score, 3),
                "size": scan.size,
            }
        )
        print(name, scan.size, f"{result.score:.3f}", result.label)
    return samples


def draw_wall(data_dir: Path) -> dict[str, list[float]]:
    """Malignant scans first, each group from the highest score to the lowest."""
    with TEST_PREDICTIONS_PATH.open(encoding="utf-8") as file:
        rows = sorted(csv.DictReader(file), key=lambda row: -float(row["score"]))
    rows.sort(key=lambda row: row["label"] != "malignant")
    size = (ACROSS * TILE, -(-len(rows) // ACROSS) * TILE)
    wall = Image.new("L", size)
    for index, row in enumerate(rows):
        scan = load_image_file(data_dir / row["file"]).convert("L")
        side = min(scan.size)
        left, top = (scan.width - side) // 2, (scan.height - side) // 2
        tile = scan.crop((left, top, left + side, top + side))
        tile = tile.resize((TILE, TILE), Image.Resampling.LANCZOS)
        wall.paste(tile, (index % ACROSS * TILE, index // ACROSS * TILE))
    save(wall, "wall", 80)
    save(Image.fromarray(pink(np.asarray(wall), 30)), "wall-pink", 80)
    return {
        label: [float(row["score"]) for row in rows if row["label"] == label]
        for label in ("malignant", "benign")
    }


def draw_app(url: str, chromium: str | None) -> None:
    """Pictures of the running app: one whole result and eight parts, each 4 by 3."""

    def shoot(page, name: str, selector: str, width: int, shift=(0, 0), size=(800, 600)) -> None:
        """A part of the page that starts at an element, `width` CSS pixels wide."""
        box = page.locator(selector).first.bounding_box()
        clip = {
            "x": box["x"] + shift[0],
            "y": box["y"] + shift[1] + page.evaluate("scrollY"),
            "width": width,
            "height": width * size[1] / size[0],
        }
        shot = Image.open(io.BytesIO(page.screenshot(clip=clip, full_page=True)))
        save(shot.convert("RGB").resize(size, Image.Resampling.LANCZOS), name, 86)

    def run(page) -> None:
        page.locator(".st-key-ps-run button:enabled").click()
        page.wait_for_selector(".ps-result")
        page.wait_for_timeout(600)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chromium)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
        page.goto(f"{url}/try")
        page.wait_for_timeout(1500)
        shoot(page, "app-scans", '[class*="st-key-ps-sample-"]', 640, (-18, -18))
        page.locator(".st-key-image_source button").nth(1).click()
        page.wait_for_timeout(300)
        shoot(page, "app-upload", ".st-key-image_source", 640, (-18, -14))
        page.locator(".st-key-image_source button").first.click()
        page.wait_for_timeout(600)
        run(page)
        shoot(page, "app", "body", 1440, (0, 0), (1800, 1125))
        shoot(page, "app-result", ".ps-result", 610, (-18, -18))
        shoot(page, "app-heatmap", ".st-key-ps-frame-gradcam", 560, (0, 40))
        shoot(page, "app-classes", ".st-key-evidence", 600, (-50, -90))
        page.locator("#theme").click()
        page.wait_for_timeout(400)
        shoot(page, "app-dark", "body", 1200, (60, 0))
        page.locator("#theme").click()
        page.goto(f"{url}/performance")
        page.wait_for_timeout(1500)
        shoot(page, "app-threshold", ".st-key-ps-card-explore", 640, (540, 16))
        browser.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "curated_busi")
    parser.add_argument("--app", metavar="URL", help="only take pictures of the app served there")
    parser.add_argument("--chromium", help="path to a Chromium executable, if not Playwright's own")
    args = parser.parse_args()

    if args.app:
        draw_app(args.app.rstrip("/"), args.chromium)
        return 0
    IMAGES.mkdir(parents=True, exist_ok=True)
    threshold = load_evaluation()["test"]["threshold"]
    data = {"threshold": round(threshold, 3), "samples": draw_samples(load_model(), threshold)}
    data["wall"] = draw_wall(args.data)
    (HOME / "data.json").write_text(json.dumps(data, separators=(",", ":")) + "\n", "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
