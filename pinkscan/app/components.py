"""Design-system components. Each returns a small, escaped HTML fragment.

Pages compose fragments and pass them to ``render``. Text coming from the
translation table may use a tiny Markdown subset (bold, code, links, "- "
lists), converted by ``inline_markdown``/``markdown_block``.
"""

import base64
import io
import re
from collections.abc import Iterable, Sequence
from html import escape

import streamlit as st
from PIL import Image

_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CODE = re.compile(r"`(.+?)`")
_LINK = re.compile(r"\[(.+?)\]\((https?://[^)\s]+)\)")


def render(*fragments: str) -> None:
    st.html("".join(fragments))


def inline_markdown(text: str) -> str:
    """Escape ``text`` and convert **bold**, `code` and [links](https://...)."""
    html = escape(text, quote=False)
    html = _BOLD.sub(r"<strong>\1</strong>", html)
    html = _CODE.sub(r"<code>\1</code>", html)
    return _LINK.sub(r'<a class="ps-link" href="\2" target="_blank" rel="noopener">\1</a>', html)


def markdown_block(text: str) -> str:
    """Paragraphs and "- " bullet lists, with inline Markdown."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if lines and all(line.startswith("- ") for line in lines):
        items = "".join(f"<li>{inline_markdown(line[2:])}</li>" for line in lines)
        return f"<ul>{items}</ul>"
    return "".join(f"<p>{inline_markdown(line)}</p>" for line in lines)


def page_header(title: str, subtitle: str | None = None) -> str:
    sub = f"<p>{inline_markdown(subtitle)}</p>" if subtitle else ""
    return f'<div class="ps-page-header"><h1>{escape(title)}</h1>{sub}</div>'


def page_top() -> str:
    """Room for the floating bar above every page."""
    return '<div class="ps-page-top"></div>'


def section_title(title: str) -> str:
    return f'<div class="ps-section-title"><h2>{escape(title)}</h2></div>'


def card(title: str | None, body: str) -> str:
    heading = f'<div class="ps-card-title">{escape(title)}</div>' if title else ""
    return f'<div class="ps-card">{heading}{body}</div>'


def text(content: str) -> str:
    return f'<div class="ps-card-text">{markdown_block(content)}</div>'


def kpi(value: str, label: str, sub: str = "", tooltip: str = "") -> str:
    title = f' title="{escape(tooltip)}"' if tooltip else ""
    return (
        f'<div class="ps-kpi"{title}><div class="ps-kpi-value">{escape(value)}</div>'
        f'<div class="ps-kpi-label">{escape(label)}</div>'
        f'<div class="ps-kpi-sub">{escape(sub)}</div></div>'
    )


def hero(title: str, lead: str) -> str:
    return f'<div class="ps-hero"><h1>{escape(title)}</h1><p>{inline_markdown(lead)}</p></div>'


def image_uri(image: Image.Image) -> str:
    """``image`` as a JPEG data URI, for markup that lays pictures over each other."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=90)
    return f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}"


def scanner(image: Image.Image, overlay: Image.Image, alt: str, tags: Iterable[str]) -> str:
    """Scan with a light bar that uncovers ``overlay``, and ``tags`` along its base."""
    values = "".join(f"<strong>{escape(tag)}</strong>" for tag in tags)
    return (
        f'<div class="ps-scanner"><img src="{image_uri(image)}" alt="{escape(alt)}">'
        f'<img class="ps-scanner-heat" src="{image_uri(overlay)}" alt="">'
        f'<span class="ps-scanner-bar"></span><div class="ps-scanner-tag">{values}</div></div>'
    )


def stat_head(value: str, label: str) -> str:
    return (
        f'<div class="ps-stat-head"><div class="ps-stat-value">{escape(value)}</div>'
        f'<div class="ps-stat-label">{escape(label)}</div></div>'
    )


def roc_stat(value: str, label: str, curve: Iterable[tuple[float, float]], tooltip: str) -> str:
    """Tile with the ROC curve, given as (false, true) positive rates, along its base."""
    path, last = [], (0.0, 0.0)
    for fpr, tpr in curve:
        path += [
            f"{fpr * 600:.1f},{300 - last[1] * 280:.1f}",
            f"{fpr * 600:.1f},{300 - tpr * 280:.1f}",
        ]
        last = (fpr, tpr)
    line = " ".join(path)
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 300" preserveAspectRatio="none">'
        '<defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0" stop-color="#E0106F" stop-opacity=".22"/>'
        '<stop offset="1" stop-color="#E0106F" stop-opacity="0"/></linearGradient></defs>'
        f'<polygon fill="url(#g)" points="0,300 {line} 600,300"/>'
        f'<polyline fill="none" stroke="#E0106F" stroke-width="3" '
        f'vector-effect="non-scaling-stroke" points="0,300 {line}"/></svg>'
    )
    uri = f"data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}"
    return (
        f'<div class="ps-stat" title="{escape(tooltip)}">{stat_head(value, label)}'
        f'<img class="ps-stat-curve" src="{uri}" alt=""></div>'
    )


def dot_stat(value: str, label: str, right: int, total: int, caption: str, tooltip: str) -> str:
    """Tile with one dot per test image: filled when the model was right.

    The number of columns divides ``total`` when it can, so the last row is full.
    """
    columns = next((n for n in (12, 11, 10, 13) if total % n == 0), 12)
    dots = '<i class="on"></i>' * right + "<i></i>" * (total - right)
    return (
        f'<div class="ps-stat" title="{escape(tooltip)}">{stat_head(value, label)}'
        f'<div class="ps-dots" style="grid-template-columns:repeat({columns},auto)" '
        f'aria-hidden="true">{dots}</div><div class="ps-stat-sub">{escape(caption)}</div></div>'
    )


def bento(*tiles: str) -> str:
    return f'<div class="ps-bento">{"".join(tiles)}</div>'


def facts(pairs: Iterable[tuple[str, str]]) -> str:
    """Short label and value pairs, with the value in large type."""
    cells = "".join(
        f"<div><strong>{escape(value)}</strong><span>{escape(label)}</span></div>"
        for label, value in pairs
    )
    return f'<div class="ps-facts">{cells}</div>'


def feature(kind: str, title: str, visual: str) -> str:
    """One tile of the feature grid; ``kind`` picks its size and colours in home.css."""
    return (
        f'<div class="ps-feature ps-feature-{kind}"><h3>{escape(title)}</h3>'
        f'<div class="ps-feature-visual">{visual}</div></div>'
    )


def features(*tiles: str) -> str:
    return f'<div class="ps-features">{"".join(tiles)}</div>'


def picture(image: Image.Image, caption: str = "", size: int = 420) -> str:
    small = image.copy()
    small.thumbnail((size, size))
    label = f"<figcaption>{escape(caption)}</figcaption>" if caption else ""
    return f'<figure><img src="{image_uri(small)}" alt="">{label}</figure>'


def score_strip(
    scores: Iterable[tuple[str, float]],
    threshold: float,
    labels: dict[str, str],
    threshold_label: str,
    marker: tuple[float, str] | None = None,
) -> str:
    """Every (dataset label, score) as a dot on a 0-1 axis, one row per class.

    Dots at or above ``threshold`` are filled. ``marker`` adds one labelled score.
    """
    by_label: dict[str, list[float]] = {name: [] for name in labels}
    for label, score in scores:
        by_label[label].append(score)
    lanes = ""
    for name, title in labels.items():
        dots = "".join(
            f'<i class="{"on" if score >= threshold else ""}" '
            f'style="left:{score * 100:.1f}%;top:{12 + 26 * (index % 4)}%"></i>'
            for index, score in enumerate(sorted(by_label[name]))
        )
        lanes += f'<span>{escape(title)}</span><div class="ps-strip-lane">{dots}</div>'
    mark = ""
    if marker is not None:
        score, text_ = marker
        side = "left" if score > 0.5 else "right"
        mark = (
            f'<b class="ps-strip-mark {side}" style="left:{score * 100:.1f}%">'
            f"<span>{escape(text_)}</span></b>"
        )
    return (
        f'<div class="ps-strip">{lanes}<div class="ps-strip-axis">'
        f'<b class="ps-strip-threshold" style="left:{threshold * 100:.1f}%">'
        f"<span>{escape(threshold_label)}</span></b>{mark}</div></div>"
    )


def rows(pairs: Iterable[tuple[str, str]]) -> str:
    body = "".join(
        f'<div class="ps-row"><span>{escape(key)}</span><strong>{escape(value)}</strong></div>'
        for key, value in pairs
    )
    return f'<div class="ps-rows">{body}</div>'


def table(
    headers: Sequence[str],
    body_rows: Iterable[Sequence[str]],
    numeric: Sequence[int] = (),
    pills: dict[str, str] | None = None,
) -> str:
    """HTML table with the pink header row.

    ``numeric`` lists right-aligned column indices; ``pills`` maps cell text to
    a pill style ("benign", "malignant" or "neutral").
    """
    pills = pills or {}
    head = "".join(
        f'<th class="ps-num">{escape(h)}</th>' if index in numeric else f"<th>{escape(h)}</th>"
        for index, h in enumerate(headers)
    )
    lines = []
    for row in body_rows:
        cells = []
        for index, value in enumerate(row):
            content = escape(str(value))
            if value in pills:
                content = f'<span class="ps-pill {pills[value]}">{content}</span>'
            cls = ' class="ps-num"' if index in numeric else ""
            cells.append(f"<td{cls}>{content}</td>")
        lines.append(f"<tr>{''.join(cells)}</tr>")
    return (
        f'<div class="ps-table-wrap"><table class="ps-table"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(lines)}</tbody></table></div>"
    )


def result_panel(kind: str, label: str, pairs: Iterable[tuple[str, str]]) -> str:
    return (
        f'<div class="ps-result {kind}"><div class="ps-result-class">{escape(label)}</div>'
        f"{rows(pairs)}</div>"
    )


def colorbar(label: str, low: str, high: str) -> str:
    return (
        f'<div class="ps-colorbar-label">{escape(label)}</div>'
        f'<div class="ps-colorbar"><span>{escape(low)}</span>'
        f'<div class="ps-colorbar-gradient"></div><span>{escape(high)}</span></div>'
    )


def terms(content: str) -> str:
    """Lines written "Term: explanation" as two aligned columns."""
    pairs = (line.split(": ", 1) for line in content.strip().splitlines())
    items = "".join(
        f"<div><dt>{escape(term.strip())}</dt><dd>{inline_markdown(body)}</dd></div>"
        for term, body in pairs
    )
    return f'<dl class="ps-terms">{items}</dl>'


def pills(items: Iterable[str]) -> str:
    return '<div class="ps-pills">' + "".join(f"<span>{escape(i)}</span>" for i in items) + "</div>"


def references(items: Iterable[tuple[str, str, str]]) -> str:
    """Numbered references from (authors and year, title and venue, DOI)."""
    rows_html = "".join(
        f'<li><span class="ps-ref-num">{number}</span><div><strong>{escape(authors)}</strong> '
        f'{escape(title)}<br><a href="https://doi.org/{escape(doi)}" target="_blank" '
        f'rel="noopener">doi:{escape(doi)}</a></div></li>'
        for number, (authors, title, doi) in enumerate(items, start=1)
    )
    return f'<ul class="ps-refs">{rows_html}</ul>'
