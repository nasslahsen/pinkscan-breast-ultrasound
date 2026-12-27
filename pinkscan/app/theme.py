"""PinkScan visual theme: loads the design-system CSS and switches light/dark.

The styles live in ``pinkscan/app/styles/`` as plain CSS, split by concern.
Dark mode works as in the original design: a marker element switches the
CSS variables in ``tokens.css``; every other rule reads those variables.
"""

from functools import cache
from pathlib import Path

import streamlit as st

from pinkscan.app.icons import icon_css

STYLES_DIR = Path(__file__).parent / "styles"
STYLE_FILES = (
    "tokens.css",
    "base.css",
    "navigation.css",
    "components.css",
    "home.css",
    "animations.css",
)
LOGO_PATH = Path(__file__).parent / "assets" / "logo.svg"


@cache
def stylesheet() -> str:
    css = [(STYLES_DIR / name).read_text(encoding="utf-8") for name in STYLE_FILES]
    return "\n".join([*css, icon_css()])


def apply_theme(dark: bool) -> None:
    """Inject the stylesheet and the theme marker. Call once per run, before the page."""
    marker = "ps-theme-dark" if dark else "ps-theme-light"
    st.html(f'<style>{stylesheet()}</style><div class="ps-theme-marker {marker}"></div>')
    st.logo(str(LOGO_PATH), size="large")
