"""The design system: stylesheet, icons, components and translations."""

import re

import pytest

from pinkscan.app import components
from pinkscan.app.i18n import STRINGS
from pinkscan.app.icons import _PATHS, icon, icon_css
from pinkscan.app.theme import LOGO_PATH, STYLE_FILES, STYLES_DIR, stylesheet
from pinkscan.config import ROOT


def test_stylesheet_includes_every_style_file_and_icon():
    css = stylesheet()
    for name in STYLE_FILES:
        assert (STYLES_DIR / name).read_text(encoding="utf-8") in css
    for name in _PATHS:
        assert f".ps-i-{name} " in css
    assert "body:has(.ps-theme-dark)" in css
    assert LOGO_PATH.is_file()


def test_css_braces_are_balanced():
    css = stylesheet()
    assert css.count("{") == css.count("}")


def test_fonts_referenced_by_the_config_exist():
    config = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    urls = re.findall(r'url = "app/(static/fonts/[^"]+)"', config)
    assert urls
    for url in urls:
        assert (ROOT / url).is_file(), url


def test_icon_markup_and_unknown_icon():
    assert icon("flask") == '<i class="ps-svg ps-i-flask" aria-hidden="true"></i>'
    assert "data:image/svg+xml," in icon_css()
    with pytest.raises(KeyError):
        icon("nope")


def test_components_escape_text():
    assert "<script>" not in components.card("<script>", components.text("<b>hi</b>"))
    assert "&lt;b&gt;" in components.text("<b>hi</b>")


def test_inline_markdown_links_bold_and_code():
    html = components.inline_markdown("**bold** `code` [DOI](https://doi.org/x)")
    assert "<strong>bold</strong>" in html
    assert "<code>code</code>" in html
    assert 'href="https://doi.org/x"' in html
    assert "href" not in components.inline_markdown("[x](javascript:alert(1))")


def test_markdown_block_lists():
    assert components.markdown_block("- a\n- b") == "<ul><li>a</li><li>b</li></ul>"


def test_score_strip_positions():
    names = {"malignant": "Malignant", "benign": "Benign"}
    strip = components.score_strip([("benign", 0.25)], 0.7, names, "0.700", (0.9, "This image"))
    assert '<i class="" style="left:25.0%' in strip
    assert 'ps-strip-threshold" style="left:70.0%' in strip
    assert 'ps-strip-mark left" style="left:90.0%' in strip


def test_every_string_has_both_languages():
    for key, values in STRINGS.items():
        assert set(values) == {"en", "fr"}, key
