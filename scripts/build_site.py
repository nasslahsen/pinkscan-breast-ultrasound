"""Build the static web version of PinkScan into web/dist/.

The first page presents the app and is written by hand in web/home/. The other pages are the
Streamlit pages: each one is run headlessly in both languages and its element tree is written
out as plain HTML, so the website and the app cannot drift apart.
The model is exported to ONNX and runs in the visitor's browser (web/app.js), so there is no
server and an uploaded image never leaves the visitor's device.

Usage:
  npm ci --prefix web
  uv run --group site python scripts/build_site.py
"""

import argparse
import base64
import hashlib
import json
import re
import shutil
import sys
from html import escape
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from matplotlib import colormaps  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from pinkscan.app.i18n import LANGUAGES, translate  # noqa: E402
from pinkscan.app.theme import LOGO_PATH, stylesheet  # noqa: E402
from pinkscan.config import (  # noqa: E402
    BACKBONE_LAYER,
    CLASSIFIER_LAYER,
    IMAGE_SIZE,
    MAX_UPLOAD_BYTES,
    MIN_IMAGE_SIDE,
    RESCALE_LAYER,
    SAMPLES_DIR,
)
from pinkscan.core.evaluation import (  # noqa: E402
    load_evaluation,
    load_test_scores,
    percent,
)
from pinkscan.core.gradcam import MAX_OVERLAY_SIDE  # noqa: E402
from pinkscan.core.inference import load_model  # noqa: E402

WEB = ROOT / "web"
DIST = WEB / "dist"
MODULES = WEB / "node_modules"
SITE_URL = "https://pinkscan.oumayma.workers.dev"

# Page script -> (path on the site, title)
PAGES = {
    "home": ("", "nav_home"),
    "analyze": ("try", "nav_analyze"),
    "performance": ("performance", "nav_performance"),
    "about": ("about", "nav_about"),
}
# Sentences that differ on the website, where the model runs in the browser.
WEB_TEXT = {"upload_note": "web_upload_note", "about_privacy_body": "web_privacy_body"}
VENDOR = {
    "onnxruntime-web/dist/ort.wasm.min.mjs": "ort.wasm.min.mjs",
    "onnxruntime-web/dist/ort-wasm-simd-threaded.mjs": "ort-wasm-simd-threaded.mjs",
    "onnxruntime-web/dist/ort-wasm-simd-threaded.wasm": "ort-wasm-simd-threaded.wasm",
    "plotly.js-cartesian-dist-min/plotly-cartesian.min.js": "plotly-cartesian.min.js",
    "jspdf/dist/jspdf.umd.min.js": "jspdf.umd.min.js",
}
STREAMLIT_KEY = re.compile(r"^\$\$ID-[0-9a-f]+-(.+)$")
DATA_URI = re.compile(r"data:image/(jpeg|svg\+xml);base64,([A-Za-z0-9+/=]+)")


def page_path(page: str, lang: str) -> str:
    slug = PAGES[page][0]
    if page == "home":
        return "/"  # one first page, in English
    return f"/{slug}" if lang == "en" else f"/fr/{slug}"


def key_class(proto) -> str:
    """The ``st-key-...`` class Streamlit derives from a widget or container key."""
    match = STREAMLIT_KEY.match(getattr(proto, "id", ""))
    return f"st-key-{match[1]}" if match and match[1] != "None" else ""


class PageWriter:
    """Writes a page's element tree with the test ids that the stylesheet targets."""

    def __init__(self, lang: str):
        self.lang = lang
        self.source = 0  # the image source to show as chosen: 0 sample, 1 upload

    def children(self, node) -> str:
        return "".join(self.write(child) for child in node.children.values())

    def write(self, node) -> str:
        proto, kind = node.proto, node.type
        if kind == "column":
            return (
                f'<div data-testid="stColumn" style="flex:{proto.weight:g} 1 0">'
                f'<div data-testid="stVerticalBlock">{self.children(node)}</div></div>'
            )
        if kind == "flex_container":
            key = key_class(proto)
            if key == "st-key-ps-toolbar":
                return ""  # part of the site header
            horizontal = proto.flex_container.direction == proto.flex_container.HORIZONTAL
            block = "stHorizontalBlock" if horizontal else "stVerticalBlock"
            return (
                f'<div data-testid="stLayoutWrapper"><div data-testid="{block}" class="{key}">'
                f"{self.children(node)}</div></div>"
            )
        writer = getattr(self, f"write_{kind}", None)
        if writer is None:
            raise NotImplementedError(f"no static version of the {kind!r} element")
        body = writer(proto)
        if not body:
            return ""
        return f'<div data-testid="stElementContainer" class="{key_class(proto)}">{body}</div>'

    def write_html(self, proto) -> str:
        if "<style>" in proto.body:
            return ""  # the stylesheet is a file here
        return f'<div data-testid="stHtml">{proto.body}</div>'

    def write_page_link(self, proto) -> str:
        page = proto.page or "home"
        return (
            f'<div data-testid="stPageLink"><a href="{page_path(page, self.lang)}">'
            f"<p>{escape(proto.label)}</p></a></div>"
        )

    def write_button(self, proto) -> str:
        disabled = " disabled" if proto.disabled else ""
        return (
            f'<div class="stButton"><button type="button" kind="{proto.type}"{disabled}>'
            f"<p>{escape(proto.label)}</p></button></div>"
        )

    def write_download_button(self, proto) -> str:
        kind = proto.url.rsplit(".", 1)[-1].lower()
        return (
            f'<div data-testid="stDownloadButton" data-kind="{kind}"><button type="button">'
            f"<p>{escape(proto.label)}</p></button></div>"
        )

    def write_button_group(self, proto) -> str:
        chosen = {self.source} if "image_source" in proto.id else set(proto.default)
        buttons = "".join(
            f'<button type="button" role="radio" aria-checked="{str(i in chosen).lower()}">'
            f"<p>{escape(option.content)}</p></button>"
            for i, option in enumerate(proto.options)
        )
        return (
            f"{self.label(proto)}"
            f'<div data-testid="stButtonGroup" role="radiogroup" '
            f'aria-label="{escape(proto.label)}">{buttons}</div>'
        )

    def write_slider(self, proto) -> str:
        return (
            f'<div data-testid="stSlider">{self.label(proto)}<div class="web-slider">'
            f'<output></output><input type="range" min="{proto.min:g}" max="{proto.max:g}" '
            f'step="{proto.step:g}" value="{proto.default[0]:g}" '
            f'aria-label="{escape(proto.label)}"></div></div>'
        )

    def write_file_uploader(self, proto) -> str:
        accept = ",".join(proto.type)
        return (
            '<div data-testid="stFileUploader"><section data-testid="stFileUploaderDropzone">'
            f'<label class="web-upload"><input type="file" accept="{accept}">'
            f"<span>{escape(translate('source_upload', self.lang))}</span></label>"
            f"<div>{escape(proto.label)}</div></section>"
            '<div data-testid="stAlert" hidden><div data-testid="stAlertContentError"></div></div>'
            "</div>"
        )

    def write_image(self, proto) -> str:
        return '<div data-testid="stImage"><img alt=""></div>'

    def write_plotly_chart(self, proto) -> str:
        figure = json.loads(proto.spec)
        figure["layout"].pop("template", None)
        return (
            f'<div class="stPlotlyChart" style="height:{figure["layout"]["height"]}px">'
            f'<script type="application/json">{script_json(figure)}</script></div>'
        )

    @staticmethod
    def label(proto) -> str:
        if proto.label_visibility.value != proto.label_visibility.VISIBLE:
            return ""
        return f'<div data-testid="stWidgetLabel"><p>{escape(proto.label)}</p></div>'


def script_json(value) -> str:
    """JSON that is safe inside a <script> element."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def run_page(page: str, lang: str, dark: bool = False) -> AppTest:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    app.session_state["language"] = lang
    app.session_state["dark_mode"] = dark
    app.run()
    if page != "home":
        app.switch_page(f"pinkscan/app/pages/{page}.py").run()
    if app.exception:
        raise RuntimeError(app.exception[0].value)
    return app


def web_text(html: str, lang: str) -> str:
    """Swap the sentences about where images go for the browser version's."""
    from pinkscan.app.components import terms

    for key, web_key in WEB_TEXT.items():
        old, new = translate(key, lang), translate(web_key, lang)
        if key.endswith("_body"):
            old, new = terms(old), terms(new)
        else:
            old, new = escape(old, quote=False), escape(new, quote=False)
        html = html.replace(old, new)
    return html


def extract_images(html: str) -> str:
    """Move embedded pictures to files, so the pages stay small and the pictures are cached."""

    def save(match: re.Match) -> str:
        data = base64.b64decode(match[2])
        suffix = "jpg" if match[1] == "jpeg" else "svg"
        name = f"{hashlib.sha256(data).hexdigest()[:16]}.{suffix}"
        (DIST / "assets" / "img").mkdir(parents=True, exist_ok=True)
        (DIST / "assets" / "img" / name).write_bytes(data)
        return f"/assets/img/{name}"

    return DATA_URI.sub(save, html)


def analyze_views(lang: str) -> str:
    """The input view for both image sources and the result view, as templates for app.js."""
    writer = PageWriter(lang)
    app = run_page("analyze", lang)
    sample = writer.children(app.main)
    app.button_group(key="image_source").set_value("upload").run()
    writer.source = 1
    upload = writer.children(app.main)
    writer.source = 0
    app.button_group(key="image_source").set_value("sample").run()
    app.button(key="sample-4").click().run()
    app.button(key="ps-run").click().run()
    result = writer.children(app.main)
    return (
        f'<div id="view">{sample}</div>'
        f'<template id="view-sample">{sample}</template>'
        f'<template id="view-upload">{upload}</template>'
        f'<template id="view-result">{result}</template>'
    )


def document(page: str, lang: str, body: str, version: str, data: dict) -> str:
    def t(key: str) -> str:
        return escape(translate(key, lang))

    other = "fr" if lang == "en" else "en"
    links = "".join(
        f'<a data-testid="stTopNavLink" href="{page_path(name, lang)}"'
        f"{' aria-current=page' if name == page else ''}><span>{t(title)}</span></a>"
        for name, (_, title) in PAGES.items()
    )
    title = f"{t(PAGES[page][1])} · PinkScan"
    description = t("home_lead")
    path = page_path(page, lang)
    alternates = "".join(
        f'<link rel="alternate" hreflang="{code}" href="{SITE_URL}{page_path(page, code)}">'
        for code in LANGUAGES
    )
    return f"""<!DOCTYPE html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{description}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{description}">
<meta property="og:type" content="website">
<meta property="og:url" content="{SITE_URL}{path}">
<meta property="og:image" content="{SITE_URL}/assets/social-preview.png">
<meta name="twitter:card" content="summary_large_image">
<link rel="canonical" href="{SITE_URL}{path}">{alternates}
<link rel="icon" href="/assets/favicon.png" type="image/png">
<link rel="stylesheet" href="/assets/site.css?v={version}">
<script type="module" src="/assets/app.js?v={version}"></script>
</head>
<body data-page="{page}">
<div class="ps-theme-marker ps-theme-light"></div>
<script>try{{if(localStorage.theme==="dark")document.querySelector(".ps-theme-marker")\
.className="ps-theme-marker ps-theme-dark"}}catch{{}}</script>
<header data-testid="stHeader"><div data-testid="stToolbar">
<a class="web-brand" href="{page_path("home", lang)}"><img src="/assets/logo.svg" alt="" \
data-testid="stHeaderLogo"></a>
<button type="button" class="web-menu" aria-expanded="false" aria-controls="nav" \
aria-label="{t("web_menu")}"><i></i><i></i></button>
<nav id="nav">{links}</nav>
</div></header>
<div class="st-key-ps-toolbar">
<div class="stButton"><a class="web-pill" href="{page_path(page, other)}" hreflang="{other}" \
aria-label="{LANGUAGES[other]}"><p>{other.upper()}</p></a></div>
<div class="stButton"><button type="button" id="theme" data-dark="{t("theme_dark")}" \
data-light="{t("theme_light")}"><p>{t("theme_dark")}</p></button></div>
</div>
<main data-testid="stMain"><div data-testid="stMainBlockContainer">
<div data-testid="stVerticalBlock">{body}</div>
</div></main>
<script type="application/json" id="data">{script_json(data)}</script>
</body>
</html>
"""


def export_model() -> dict:
    """Write the backbone as ONNX; return the classifier weights and the colour map.

    The head is one sigmoid unit after global average pooling, so app.js computes the score and
    the Grad-CAM map (whose gradients are then the unit's weights) from the last feature map.
    """
    import tensorflow as tf
    import tf2onnx

    model = load_model()

    @tf.function(input_signature=[tf.TensorSpec((1, *IMAGE_SIZE, 3), tf.float32, name="image")])
    def features(image):
        rescaled = model.get_layer(RESCALE_LAYER)(image)
        return {"features": model.get_layer(BACKBONE_LAYER)(rescaled, training=False)}

    tf2onnx.convert.from_function(
        features,
        input_signature=features.input_signature,
        opset=17,
        output_path=str(DIST / "assets" / "backbone.onnx"),
    )
    weights, bias = model.get_layer(CLASSIFIER_LAYER).get_weights()
    colours = (colormaps["turbo"](np.arange(256))[:, :3] * 255).astype(int)
    return {
        "weights": [float(w) for w in weights[:, 0]],
        "bias": float(bias[0]),
        "turbo": colours.flatten().tolist(),
        "size": IMAGE_SIZE[0],
        "maxOverlaySide": MAX_OVERLAY_SIDE,
    }


def page_data(page: str, lang: str) -> dict:
    """What app.js needs on this page: numbers and the texts it fills in."""
    evaluation = load_evaluation()
    threshold, test = evaluation["threshold"]["value"], evaluation["test"]
    if page == "performance":
        return {"threshold": threshold, "scores": load_test_scores()}
    if page != "analyze":
        return {}
    samples = json.loads((SAMPLES_DIR / "samples.json").read_text(encoding="utf-8"))["samples"]
    keys = [
        "class_benign",
        "class_malignant",
        "result_label_match",
        "result_label_mismatch",
        "strip_marker",
        "gradcam_empty",
        "error_not_an_image",
        "error_too_large",
        "error_too_small",
        "web_running",
        "web_failed",
        "run_model",
        "result_class",
        "result_score",
        "result_threshold",
        "col_time",
        "col_image",
        "col_score",
        "col_output",
        *(key for key in ("pdf_title", "pdf_disclaimer", "pdf_image", "pdf_generated")),
        "pdf_model",
        "pdf_gradcam_note",
    ]
    text = {key: translate(key, lang, **placeholders(key)) for key in keys}
    text["pdf_performance"] = translate(
        "pdf_test_performance",
        lang,
        sens=percent(test["sensitivity"]["value"]),
        spec=percent(test["specificity"]["value"]),
        auc=f"{test['auc']['value']:.2f}",
        n=test["n_images"],
    )
    return {
        "threshold": threshold,
        "samples": [{"file": s["file"], "label": s["label"]} for s in samples],
        "maxBytes": MAX_UPLOAD_BYTES,
        "minSide": MIN_IMAGE_SIDE,
        "text": text,
    }


def placeholders(key: str) -> dict:
    """Keep the placeholders of the texts that app.js completes."""
    names = {"strip_marker": ["score"], "result_label_match": ["label"]}
    names["result_label_mismatch"] = ["label"]
    return {name: f"{{{name}}}" for name in names.get(key, [])}


def write_assets() -> None:
    assets = DIST / "assets"
    (assets / "vendor").mkdir(parents=True)
    for source, target in VENDOR.items():
        shutil.copy(MODULES / source, assets / "vendor" / target)
    shutil.copytree(ROOT / "static" / "fonts", assets / "fonts")
    shutil.copytree(SAMPLES_DIR, assets / "samples", ignore=shutil.ignore_patterns("*.json"))
    shutil.copy(LOGO_PATH, assets / "logo.svg")
    shutil.copy(WEB / "favicon.png", assets)
    shutil.copy(ROOT / "docs" / "images" / "social-preview.png", assets)
    shutil.copy(WEB / "app.js", assets)
    shutil.copytree(WEB / "home", assets / "home", ignore=shutil.ignore_patterns("*.html"))
    shutil.copy(WEB / "_headers", DIST)
    shutil.copy(WEB / "_redirects", DIST)
    css = stylesheet() + "\n" + (WEB / "site.css").read_text(encoding="utf-8")
    (assets / "site.css").write_text(css, encoding="utf-8")


def write_home() -> None:
    """The page that presents the app, with a version that changes with its files."""
    files = [WEB / "home" / name for name in ("home.css", "home.js", "data.json")]
    version = hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()[:10]
    html = (WEB / "home" / "index.html").read_text(encoding="utf-8")
    (DIST / "index.html").write_text(html.replace("{version}", version), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--keep-model", action="store_true", help="reuse the last model export")
    args = parser.parse_args()

    model_files = [DIST / "assets" / name for name in ("backbone.onnx", "model.json")]
    kept = {path: path.read_bytes() for path in model_files} if args.keep_model else {}
    if DIST.exists():
        shutil.rmtree(DIST)
    write_assets()
    if kept:
        for path, content in kept.items():
            path.write_bytes(content)
    else:
        model_files[1].write_text(script_json(export_model()), encoding="utf-8")
    sources = b"".join((DIST / "assets" / n).read_bytes() for n in ("site.css", "app.js"))
    version = hashlib.sha256(sources).hexdigest()[:10]
    write_home()
    for lang in LANGUAGES:
        for page in PAGES:
            if page == "home":
                continue
            if page == "analyze":
                body = analyze_views(lang)
            else:
                body = PageWriter(lang).children(run_page(page, lang).main)
            data = page_data(page, lang)
            if page == "performance":
                dark = PageWriter(lang).children(run_page(page, lang, dark=True).main)
                data["darkCharts"] = [
                    json.loads(spec)
                    for spec in re.findall(
                        r'<script type="application/json">(.*?)</script>', dark, re.S
                    )
                ]
            html = document(page, lang, web_text(extract_images(body), lang), version, data)
            target = DIST / ("" if lang == "en" else lang) / f"{PAGES[page][0]}.html"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(html, encoding="utf-8")
    size = sum(path.stat().st_size for path in DIST.rglob("*") if path.is_file())
    print(f"Wrote {DIST.relative_to(ROOT)} ({size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
