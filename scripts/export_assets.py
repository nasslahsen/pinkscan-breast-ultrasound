"""Export the demo samples, the Grad-CAM figure and docs/results.md from the test set.

Samples and figure are drawn at random (fixed seed) from test-set images only, so they were
never seen in training and are not cherry-picked. Run after scripts/train.py.

Usage:
  uv run python scripts/export_assets.py --data data/curated_busi
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pinkscan.config import (  # noqa: E402
    CROSS_VALIDATION_PATH,
    DATASET,
    EVALUATION_PATH,
    EXTERNAL_TEST_PATH,
    SAMPLES_DIR,
    SAMPLES_INDEX_PATH,
    TEST_PREDICTIONS_PATH,
)
from pinkscan.core.gradcam import compute_gradcam, overlay  # noqa: E402
from pinkscan.core.imaging import load_image_file  # noqa: E402
from pinkscan.core.inference import Prediction, load_model  # noqa: E402
from pinkscan.core.results_table import render, render_wider, replace_block  # noqa: E402

FIGURE_PATH = ROOT / "docs" / "images" / "gradcam_examples.png"
DATA_README_PATH = ROOT / "data" / "README.md"
RESULTS_PATH = ROOT / "docs" / "results.md"
OUTCOMES = {
    ("malignant", "malignant"): "True positive",
    ("benign", "benign"): "True negative",
    ("benign", "malignant"): "False positive",
    ("malignant", "benign"): "False negative",
}


def read_test_predictions(threshold: float) -> list[dict]:
    with open(TEST_PREDICTIONS_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["predicted"] = Prediction(float(row["score"]), threshold).label
        row["outcome"] = OUTCOMES[(row["label"], row["predicted"])]
    return rows


def pick_one_per_group(rows: list[dict], n: int, rng: np.random.Generator) -> list[dict]:
    """Choose up to ``n`` rows from distinct lesion groups."""
    chosen, seen = [], set()
    for i in rng.permutation(len(rows)):
        if rows[i]["group"] not in seen:
            chosen.append(rows[i])
            seen.add(rows[i]["group"])
        if len(chosen) == n:
            break
    return chosen


def export_samples(rows, data_dir: Path, per_class: int, rng) -> None:
    if SAMPLES_DIR.exists():
        shutil.rmtree(SAMPLES_DIR)
    SAMPLES_DIR.mkdir(parents=True)
    index = []
    for label in ("benign", "malignant"):
        chosen = pick_one_per_group([r for r in rows if r["label"] == label], per_class, rng)
        for number, row in enumerate(chosen, start=1):
            name = f"{label}_{number:02d}.png"
            load_image_file(data_dir / row["file"]).save(SAMPLES_DIR / name)
            index.append({"file": name, "label": label, "source_file": row["file"]})
    SAMPLES_INDEX_PATH.write_text(
        json.dumps({"dataset": DATASET, "samples": index}, indent=2), encoding="utf-8"
    )
    DATA_README_PATH.write_text(data_readme(index, rows), encoding="utf-8")


def data_readme(index: list[dict], rows: list[dict]) -> str:
    by_file = {row["file"]: row for row in rows}
    table = "\n".join(
        f"| `samples/{s['file']}` | {s['label']} | {by_file[s['source_file']]['predicted']} "
        f"| {float(by_file[s['source_file']]['score']):.3f} | `{s['source_file']}` |"
        for s in index
    )
    wrong = sum(by_file[s["source_file"]]["predicted"] != s["label"] for s in index)
    return f"""# Data

PinkScan ships the few images it needs to run the app and the tests straight after cloning.
The full dataset is downloaded separately and is never committed.

| Path | Contents | Used by |
|---|---|---|
| `samples/` | {len(index)} test-set images (PNG) | *Try the model* page, tests |
| `samples/samples.json` | file names, dataset labels, source files, credits | app, tests |
| `curated_busi/` | full dataset from `scripts/download_data.py` (git-ignored) | training |

## Sample images

The samples were drawn at random (fixed seed) from PinkScan's test split, one per lesion group,
by `scripts/export_assets.py`. The model never saw them during training. They were not chosen
to flatter it: the model gets {wrong} of the {len(index)} wrong at its operating threshold.

| File | Dataset label | Model output | Model score | Source file |
|---|---|---|---|---|
{table}

Changes from the source: renamed and converted to 8-bit RGB PNG. Pixel content is otherwise
unchanged.

## Licence and citation

The images in `samples/` and the ultrasound images in `docs/images/` are redistributed under
[{DATASET["license"]}](https://creativecommons.org/licenses/by/4.0/). If you use them, cite both
datasets:

- **{DATASET["name"]}.** {DATASET["curators"]}
  [doi:{DATASET["doi"]}]({DATASET["url"]}). Curation method described in
  {DATASET["curation_paper"]},
  [doi:{DATASET["curation_doi"]}](https://doi.org/{DATASET["curation_doi"]}).
- **BUSI.** Al-Dhabyani W., Gomaa M., Khaled H., Fahmy A. Dataset of breast ultrasound images.
  Data in Brief 28:104863 (2020),
  [doi:{DATASET["source_doi"]}](https://doi.org/{DATASET["source_doi"]}).

## Full dataset

```bash
uv run python scripts/download_data.py
```

This downloads {DATASET["name"]} from Zenodo into `data/curated_busi/` and checks every file
against its published checksum. You need it only to retrain the model or regenerate the samples
and figures; the app and the test suite run without it.
"""


def export_figure(rows, data_dir: Path, model, threshold: float, rng) -> None:
    columns = []
    for outcome in OUTCOMES.values():
        columns += pick_one_per_group([r for r in rows if r["outcome"] == outcome], 1, rng)
    fig, axes = plt.subplots(
        2, len(columns), figsize=(3.2 * len(columns), 6.8), layout="constrained", squeeze=False
    )
    for col, row in zip(axes.T, columns, strict=True):
        image = load_image_file(data_dir / row["file"])
        prediction = Prediction(float(row["score"]), threshold)
        cam = compute_gradcam(model, image, prediction.label)
        col[0].imshow(image)
        col[1].imshow(overlay(image, cam))
        col[0].set_title(
            f"{row['outcome']}\ntruth: {row['label']}, score {prediction.score:.2f}", fontsize=10
        )
        col[1].set_title(f"Grad-CAM for '{prediction.label}'", fontsize=10)
        for ax in col:
            ax.axis("off")
    fig.suptitle(
        f"Test-set examples (threshold {threshold:.3f}). Images: {DATASET['name']}, "
        f"{DATASET['license']}; overlays added.",
        fontsize=10,
    )
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=110)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "curated_busi")
    parser.add_argument("--per-class", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    evaluation = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    threshold = evaluation["threshold"]["value"]
    rows = read_test_predictions(threshold)
    rng = np.random.default_rng(args.seed)
    export_samples(rows, args.data, args.per_class, rng)
    export_figure(rows, args.data, load_model(), threshold, rng)
    results = RESULTS_PATH.read_text(encoding="utf-8")
    wider = render_wider(
        evaluation,
        json.loads(CROSS_VALIDATION_PATH.read_text(encoding="utf-8")),
        json.loads(EXTERNAL_TEST_PATH.read_text(encoding="utf-8")),
    )
    results = replace_block(replace_block(results, render(evaluation)), wider)
    RESULTS_PATH.write_text(results, encoding="utf-8")
    print(
        f"Wrote {SAMPLES_DIR.relative_to(ROOT)}, {FIGURE_PATH.relative_to(ROOT)}, docs/results.md"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
