# Reproducing the results

```bash
uv run python scripts/download_data.py      # Curated BUSI into data/curated_busi/, checksums verified
uv run python scripts/train.py              # group, split, train, pick threshold, evaluate
uv run python scripts/cross_validate.py     # five folds, three backbones (about an hour)
uv run python scripts/external_test.py      # BUS-BRA, downloaded from Zenodo (134 MB)
uv run python scripts/export_assets.py      # samples, data/README.md, Grad-CAM figure, docs/results.md
uv run pytest
```

Training takes about 3 minutes on a 4-core CPU. Seeds are fixed, but TensorFlow's CPU kernels
are not bit-for-bit deterministic, so expect small differences between runs. Run
`uv run python scripts/train.py --dry-run` to inspect the groups and the split without training.

## Tests

`uv run pytest` runs the following checks:

- Model file: loads the committed model under the pinned TensorFlow and Keras versions, and
  confirms the shipped samples score exactly as recorded in `test_predictions.csv` (so the file
  is the model that was evaluated).
- Metrics: recomputes the confusion matrix from the stored predictions with the app's
  decision rule.
- App: renders every page in English and French, runs the model from the page on a sample
  and on an upload, checks that an invalid upload shows a message instead of crashing, that the
  language and theme switches work, and that the app writes no files.
- Design system: the stylesheet, icons, fonts and translations are complete, and the
  components escape their text.
- Published numbers: the tables in `docs/results.md` and the dataset credits match `models/evaluation.json`.
- Units: grouping, splitting, metrics, confidence intervals and threshold selection.

CI runs these tests on Linux, macOS and Windows.

Lint and formatting use [ruff](https://docs.astral.sh/ruff/):

```bash
uv run ruff check .
uv run ruff format --check .
```

## Images

The performance figures and the social preview (`docs/header.html`) come from a real run of the app:

```bash
uv run --group docs playwright install chromium
uv run --group docs python scripts/capture_screenshots.py
```

Two figures come from the shipped model and the test images, so download the dataset first. Their
layout is in `docs/figures.html`:

```bash
uv run --group docs python scripts/render_figures.py
```

The README pictures of the layers, the six scans and the 57 test scans need the dataset too:

```bash
uv run --group docs python scripts/readme_pictures.py
```

`demo.webp` is a recording of the website. `gradcam_examples.png` is written by `scripts/export_assets.py` instead.
