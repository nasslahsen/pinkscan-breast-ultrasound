"""Draw the animated pictures of the README from the shipped model and its test images.

layers.webp    one scan on its way through the network, up to the score
scans.webp     the six sample scans, each turning into its heatmap
wall.webp      the 57 test images: past the threshold, a scan turns pink

Download the dataset first:

uv run python scripts/download_data.py
uv run --group docs python scripts/readme_pictures.py
"""

import argparse
import csv
import io
import sys
from pathlib import Path

import keras
import numpy as np
from PIL import Image, ImageDraw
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

IMAGES_DIR = ROOT / "docs" / "images"
FONT = ROOT / "static" / "fonts" / "inter-latin-{}-normal.woff2"
WIDTH = 1600
FRAME_MS = 80
INK, PINK, WHITE = (14, 12, 13), (255, 45, 138), (255, 255, 255)

# Black, plum, hot pink, light pink, white: brightness from 0 to 255 to a colour.
RAMP = np.stack(
    [
        np.interp(np.arange(256), [0, 64, 128, 204, 255], channel)
        for channel in zip((18, 0, 11), (120, 0, 62), PINK, (255, 150, 200), WHITE, strict=True)
    ],
    axis=1,
).astype(np.uint8)


def ease(share: float) -> float:
    share = min(max(share, 0.0), 1.0)
    return share * share * (3 - 2 * share)


def rounded(size: tuple[int, int], radius: int) -> Image.Image:
    mask = Image.new("L", (size[0] * 2, size[1] * 2), 0)
    box = (0, 0, mask.width - 1, mask.height - 1)
    ImageDraw.Draw(mask).rounded_rectangle(box, radius * 2, fill=255)
    return mask.resize(size, Image.Resampling.LANCZOS)


def save(frames: list[Image.Image], name: str) -> None:
    outline = rounded(frames[0].size, 28)
    for frame in frames:
        frame.putalpha(outline)
    frames[0].save(
        IMAGES_DIR / name,
        save_all=True,
        append_images=frames[1:],
        duration=FRAME_MS,
        loop=0,
        quality=78,
        method=4,
    )


class Writer:
    """Sets text in Inter with a browser and returns it as a picture."""

    def __init__(self, browser) -> None:
        faces = "".join(
            f"@font-face{{font-family:Inter;font-weight:{weight};"
            f"src:url({Path(str(FONT).format(weight)).as_uri()})}}"
            for weight in (500, 700)
        )
        self.page = browser.new_page()
        self.page.goto((ROOT / "docs" / "figures.html").as_uri())
        self.page.set_content(f"<style>{faces}body{{margin:0;background:none}}</style><p id=t></p>")
        self.done = {}

    def __call__(self, text: str, size: int, colour=WHITE, weight=700, width=1500) -> Image.Image:
        key = (text, size, colour, weight, width)
        if key not in self.done:
            style = (
                f"margin:0;width:max-content;max-width:{width}px;font:{weight} {size}px/1.18 Inter;"
                f"letter-spacing:{'-.045em' if weight == 700 else '-.02em'};"
                f"padding-right:.1em;color:rgb{colour}"
            )
            self.page.evaluate(
                "async ([text, style]) => { t.style.cssText = style; t.textContent = text;"
                " await document.fonts.ready; }",
                [text, style],
            )
            shot = self.page.locator("#t").screenshot(omit_background=True)
            self.done[key] = Image.open(io.BytesIO(shot)).convert("RGBA")
        return self.done[key]


def glow(scan: Image.Image, cam: np.ndarray, side: int) -> Image.Image:
    """The grey scan, turned pink where the network found its evidence."""
    grey = np.asarray(scan.convert("L").resize((side, side), Image.Resampling.LANCZOS))
    smooth = Image.fromarray(cam.astype(np.float32)).resize((side, side), Image.Resampling.BICUBIC)
    heat = np.clip((np.asarray(smooth) - 0.15) / 0.5, 0, 1)[..., None]
    pink = RAMP[np.clip(grey * 0.95 + 34 * heat[..., 0], 0, 255).astype(np.uint8)]
    mixed = grey[..., None] * 0.6 * (1 - heat) + pink * heat
    return Image.fromarray(mixed.astype(np.uint8))


def feature_maps(model, scan: Image.Image, side: int) -> list[list[Image.Image]]:
    """Two pages of feature maps for the first, a middle and the last layer."""
    steps = {"Conv1_relu": 2, "block_6_expand_relu": 3, "out_relu": 4}
    backbone = model.get_layer(BACKBONE_LAYER)
    outputs = [backbone.get_layer(name).output for name in steps]
    batch = model.get_layer(RESCALE_LAYER)(to_model_input(scan)[np.newaxis])
    result = []
    for output, across in zip(
        keras.Model(backbone.input, outputs)(batch, training=False), steps.values(), strict=True
    ):
        maps = np.asarray(output)[0].transpose(2, 0, 1)
        low, high = np.percentile(maps, (1, 99), axis=(1, 2), keepdims=True)
        # The maps with the most contrast say the most.
        ranked = np.argsort(-maps.std(axis=(1, 2)))[: across**2 * 2]
        maps = np.clip((maps - low) / np.maximum(high - low, 1e-6), 0, 1)[ranked]
        size = maps.shape[1]
        pages = []
        for page in maps.reshape(2, across, across, size, size):
            grid = page.transpose(0, 2, 1, 3).reshape(across * size, across * size)
            tile = Image.fromarray(RAMP[(grid * 255).astype(np.uint8)])
            pages.append(tile.resize((side, side), Image.Resampling.NEAREST))
        result.append(pages)
    return result


def draw_layers(model, write: Writer, threshold: float) -> None:
    side, small, edge, gap = 736, 232, 48, 22
    scan = load_image_file(SAMPLES_DIR / "malignant_02.png")
    result = predict(model, scan, threshold)
    first, middle, last = feature_maps(model, scan, side)
    picture = scan.convert("RGB").resize((side, side), Image.Resampling.LANCZOS)
    lit = glow(scan, compute_gradcam(model, scan, result.label), side)
    scored = Image.blend(lit, Image.new("RGB", lit.size, INK), 0.55)
    number = write(f"{result.score:.2f}", 300)
    scored.paste(number, ((side - number.width) // 2, (side - number.height) // 2), number)

    stages = [
        ([picture], "The scan", "224 by 224 pixels, in shades of gray."),
        (first, "First layer", "It picks out light, shadow and lines."),
        (middle, "Halfway", "Now textures, on a coarser grid of 28 by 28."),
        (last, "Last layer", "Only 7 by 7 squares are left. Bright means a pattern was found."),
        ([lit], "What counted", "The squares that raised the score, laid back over the scan."),
        (
            [scored],
            result.label.capitalize(),
            f"The score runs from 0 to 1. From {threshold:.3f}, the model says malignant.",
        ),
    ]
    height = edge + side + 32 + small + edge
    big_mask, small_mask = rounded((side, side), 32), rounded((small, small), 22)
    ring_mask = rounded((small + 16, small + 16), 28)

    def draw(index: int, page: int) -> Image.Image:
        pages, title, body = stages[index]
        canvas = Image.new("RGB", (WIDTH, height), INK)
        canvas.paste(pages[page % len(pages)], (edge, edge), big_mask)
        left = edge + side + 60
        heading = write(title, 112, PINK, width=WIDTH - left - 20)
        text = write(body, 58, weight=500, width=WIDTH - left - 50)
        top = edge + (side - heading.height - 28 - text.height) // 2
        canvas.paste(heading, (left, top), heading)
        canvas.paste(text, (left, top + heading.height + 28), text)
        for number, (thumbs, _, _) in enumerate(stages):
            x, y = edge + number * (small + gap), edge + side + 32
            thumb = thumbs[0].resize((small, small), Image.Resampling.LANCZOS)
            if number == index:
                canvas.paste(PINK, (x - 8, y - 8), ring_mask)
            else:
                thumb = Image.blend(thumb, Image.new("RGB", thumb.size, INK), 0.5)
            canvas.paste(thumb, (x, y), small_mask)
        return canvas

    hold, fade = 26, 5
    frames = []
    for index in range(len(stages)):
        following = draw((index + 1) % len(stages), 0)
        halves = [draw(index, 0), draw(index, 1)]
        frames += [halves[frame // (hold // 2)].copy() for frame in range(hold)]
        frames += [
            Image.blend(halves[1], following, ease((step + 1) / (fade + 1))) for step in range(fade)
        ]
    save(frames, "layers.webp")


def draw_scans(model, threshold: float) -> None:
    """Three benign scans above three malignant ones, in the order of the README table."""
    gap = 16
    side = (WIDTH - 2 * gap) // 3
    pairs = []
    for path in sorted(SAMPLES_DIR.glob("*.png")):
        scan = load_image_file(path)
        result = predict(model, scan, threshold)
        print(f"{path.name}  {result.score:.3f}  {result.label}")
        plain = scan.convert("RGB").resize((side, side), Image.Resampling.LANCZOS)
        pairs.append((plain, glow(scan, compute_gradcam(model, scan, result.label), side)))

    mask = rounded((side, side), 28)
    frames = []
    for frame in range(90):
        canvas = Image.new("RGBA", (WIDTH, 2 * side + gap), (0, 0, 0, 0))
        for index, (scan, heat) in enumerate(pairs):
            column, row = index % 3, index // 3
            start = 6 + 5 * column + 5 * row
            # The heatmap is wiped in from the left, held, then wiped away.
            shown = ease((frame - start) / 16) - ease((frame - start - 50) / 14)
            edge = round(shown * side)
            tile = scan.copy()
            tile.paste(heat.crop((0, 0, edge, side)), (0, 0))
            if 0 < edge < side:
                ImageDraw.Draw(tile).rectangle((edge - 3, 0, edge + 2, side), fill="white")
            canvas.paste(tile, (column * (side + gap), row * (side + gap)), mask)
        frames.append(canvas)
    frames[0].save(
        IMAGES_DIR / "scans.webp",
        save_all=True,
        append_images=frames[1:],
        duration=FRAME_MS,
        loop=0,
        quality=70,
        method=4,
    )


def draw_wall(write: Writer, data_dir: Path, threshold: float) -> None:
    """Malignant scans above, benign below, each group from the highest score to the lowest."""
    with TEST_PREDICTIONS_PATH.open(encoding="utf-8") as file:
        rows = sorted(csv.DictReader(file), key=lambda row: -float(row["score"]))
    across, gap, edge = 12, 10, 40
    side = (WIDTH - 2 * edge - (across - 1) * gap) // across
    mask, inner = rounded((side, side), 18), rounded((side - 10, side - 10), 14)
    groups = []
    for label in ("malignant", "benign"):
        tiles = []
        for row in rows:
            if row["label"] != label:
                continue
            scan = load_image_file(data_dir / row["file"]).convert("L")
            size = min(scan.size)
            left, top = (scan.width - size) // 2, (scan.height - size) // 2
            scan = scan.crop((left, top, left + size, top + size))
            small = scan.resize((side - 10, side - 10), Image.Resampling.LANCZOS)
            pink = np.clip(np.asarray(small) * 0.95 + 30, 0, 255).astype(np.uint8)
            tiles.append(
                (
                    float(row["score"]),
                    scan.resize((side, side), Image.Resampling.LANCZOS).convert("RGB"),
                    Image.fromarray(RAMP[pink]),
                )
            )
        groups.append((label, tiles))

    head, between = 96, 34
    tops, y = [], 30
    for _, tiles in groups:
        tops.append(y)
        y += head + -(-len(tiles) // across) * (side + gap) + between
    height = y + 96

    def draw(limit: float) -> Image.Image:
        canvas = Image.new("RGB", (WIDTH, height), INK)
        for (label, tiles), top in zip(groups, tops, strict=True):
            hits = sum(score >= limit for score, _, _ in tiles)
            words = "caught" if label == "malignant" else "false alarms"
            title = write(label.capitalize(), 64)
            count = write(f"{hits} of {len(tiles)} {words}", 64, PINK)
            canvas.paste(title, (edge, top), title)
            canvas.paste(count, (WIDTH - edge - count.width, top), count)
            for index, (score, grey, pink) in enumerate(tiles):
                x = edge + index % across * (side + gap)
                y = top + head + index // across * (side + gap)
                if score >= limit:
                    canvas.paste(PINK, (x, y), mask)
                    canvas.paste(pink, (x + 5, y + 5), inner)
                else:
                    canvas.paste(grey, (x, y), mask)
        pen = ImageDraw.Draw(canvas)
        name, value = write("Threshold", 48), write(f"{limit:.3f}", 48, PINK)
        middle = height - 78
        canvas.paste(name, (edge, middle - name.height // 2), name)
        canvas.paste(value, (WIDTH - edge - value.width, middle - value.height // 2), value)
        start, end = edge + 290, WIDTH - edge - 180
        knob = start + limit * (end - start)
        pen.rounded_rectangle((start, middle - 6, end, middle + 6), 6, fill=(78, 72, 75))
        pen.rounded_rectangle((start, middle - 6, knob, middle + 6), 6, fill=PINK)
        pen.ellipse((knob - 22, middle - 22, knob + 22, middle + 22), fill="white")
        return canvas

    stops = [(0, threshold), (18, threshold), (42, 0.35), (54, 0.35), (86, 0.88), (98, 0.88)]
    stops += [(114, threshold), (120, threshold)]
    frames = []
    for frame in range(120):
        before, after = next(p for p in zip(stops, stops[1:], strict=False) if frame < p[1][0])
        share = ease((frame - before[0]) / (after[0] - before[0]))
        frames.append(draw(before[1] + (after[1] - before[1]) * share))
    save(frames, "wall.webp")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "curated_busi")
    parser.add_argument("--chromium", help="path to a Chromium executable, if not Playwright's own")
    args = parser.parse_args()

    threshold = load_evaluation()["test"]["threshold"]
    model = load_model()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chromium)
        write = Writer(browser)
        draw_layers(model, write, threshold)
        draw_wall(write, args.data, threshold)
        browser.close()
    draw_scans(model, threshold)
    return 0


if __name__ == "__main__":
    sys.exit(main())
