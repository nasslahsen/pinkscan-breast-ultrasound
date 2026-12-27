# Architecture

## Repository layout

```text
app.py                     Streamlit entry point: theme, navigation, toolbar
pinkscan/
  config.py                paths, dataset credits and constants shared by everything
  core/                    model code, no Streamlit
    imaging.py             image validation and the single preprocessing function
    inference.py           model loading, scoring and the decision rule
    gradcam.py             Grad-CAM and the aspect-preserving overlay
    evaluation.py          reading evaluation.json and formatting metrics
    results_table.py       the generated tables in docs/results.md
  training/                grouping, splitting, model definition, metrics
  app/                     the Streamlit app
    pages/                 home, analyze, performance, about
    state.py               session state, cached resources, language and theme switches
    theme.py               loads the stylesheet and switches light/dark
    styles/                the design system as plain CSS (see below)
    components.py          small escaped HTML fragments (cards, KPI tiles, tables, ...)
    icons.py               line icons as CSS masks
    i18n.py                all English and French text
    charts.py              Plotly figures in the PinkScan palette
    report.py              one-page PDF, headed "not a medical report"
    assets/logo.svg        the logo
scripts/                   download_data.py, train.py, export_assets.py, build_site.py,
                           capture_screenshots.py, render_figures.py,
                           readme_pictures.py, site_pictures.py
web/                       browser code and Cloudflare settings of the static website;
                           home/ is its first page, which presents the app
models/                    model file, evaluation.json, test_predictions.csv, training history
data/                      six sample images; README.md with sources, licence and citations
static/fonts/              self-hosted Inter (SIL OFL)
docs/                      results, method, data, reproduction and architecture notes; images/
tests/                     unit, real-model, design-system and headless app tests
```

`pinkscan/core` and `pinkscan/training` never import Streamlit, so the training script and
the tests use exactly the code the app runs.

## Overview

```mermaid
flowchart LR
    subgraph offline["Offline: scripts/"]
        direction TB
        zenodo[("Curated BUSI<br>Zenodo")] --> download["download_data.py<br>checksums verified"]
        download --> group["Group near-identical frames<br>(thumbnail NCC)"]
        group --> split["Grouped, stratified split<br>70 / 15 / 15"]
        split --> train["Fine-tune MobileNetV2"]
        train --> threshold["Pick threshold<br>on validation"]
        threshold --> test["Score the test set once"]
        test --> export["export_assets.py"]
    end

    subgraph repo["Committed artefacts"]
        direction TB
        model[("models/<br>model, evaluation.json,<br>test predictions")]
        samples[("data/samples/<br>6 test images")]
        figures[("Results tables<br>and figures")]
    end

    subgraph runtime["Streamlit app: app.py"]
        direction TB
        pages["pinkscan/app<br>pages, theme, i18n, PDF"] --> core["pinkscan/core<br>preprocess, score,<br>threshold, Grad-CAM"]
    end

    test --> model
    export --> samples
    export --> figures
    model --> core
    model --> pages
    samples --> pages
    user(["Browser"]) <--> pages

    classDef hot fill:#E0106F,stroke:#E0106F,color:#FFFFFF
    classDef bubble fill:#FFC2DD,stroke:#FFC2DD,color:#45021F
    classDef berry fill:#FFF2F8,stroke:#E0106F,color:#45021F
    class zenodo,download,group,split,train,threshold,test,export hot
    class model,samples,figures bubble
    class pages,core,user berry
```

Uploaded images are processed in memory and never written to disk.

## Website

The first page (`web/home/`) and the workspace where the model runs (`web/workspace/`) are written
by hand. For the results and about pages, `scripts/build_site.py` runs the Streamlit page headlessly
in both languages and writes its elements as static HTML in `web/dist/`. It also splits the model in
two: the MobileNetV2 backbone becomes an ONNX file that ONNX Runtime Web runs in the browser,
and the classifier weights go in a JSON file, from which `web/model.js` computes the score and the
Grad-CAM map. `web/model.js` also resizes images with Pillow's integer arithmetic, so the browser
gives the app's score to three decimals on all 57 test images.

```bash
npm ci --prefix web
uv run --group site python scripts/build_site.py
npx wrangler deploy --config web/wrangler.jsonc
```

## Design system

One hue, from hot pink to white, on one grid. `tokens.css` sets the page width, a 20 px gap and a
32 px padding, and every row is made of equal halves, thirds, fifths or sixths, so boxes on all
pages start and end on the same lines as the floating bar. Images keep square frames whatever their
shape. The page reserves the scrollbar's width on both sides, which keeps it centred under the bar.

The logo draws the contours of a Grad-CAM map. On the home page a light bar sweeps a real ultrasound
image and uncovers its map, in CSS only. Hot pink marks one thing
per page: the hero, the main button or a malignant result. Tiles are white on a pale page.
Apple devices use their system font and everything else uses Inter.

The home page tiles, the sample gallery, the threshold explorer and the test-image strip all use real
model output: `core/evaluation.py` recounts errors from `models/test_predictions.csv`. Moving that
threshold never changes the one the app applies.

| File | Contents |
|---|---|
| `styles/tokens.css` | colours, radii and fonts as CSS variables, with dark-mode values |
| `styles/base.css` | page, typography, buttons, inputs, uploader, alerts |
| `styles/navigation.css` | the floating bar, page links, language and theme switches, mobile drawer |
| `styles/components.css` | cards, KPI tiles, tables, result panel, sample gallery, score strip, references |
| `styles/home.css` | page headers and the home page sections |
| `styles/animations.css` | the entrance animation; all motion is disabled under `prefers-reduced-motion` |

`theme.apply_theme` injects the stylesheet once per run with a marker element; dark mode
swaps the variables in `tokens.css` when the marker says so, and every other rule reads those
variables. Pages build their layout from `components.py`, which escapes all text and supports
a small Markdown subset (bold, code, links, lists) for translated strings.

The navigation is Streamlit's own top navigation, restyled, so it collapses into a drawer on
phones. The fonts are served from `static/` (`server.enableStaticServing`), so the app makes no
requests to third-party font servers.
