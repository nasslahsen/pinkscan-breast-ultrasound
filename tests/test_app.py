"""Render every page headlessly with Streamlit's AppTest and exercise the main flows."""

from html import escape
from pathlib import Path

import pytest
from conftest import png_bytes
from streamlit.testing.v1 import AppTest

from pinkscan.app.i18n import STRINGS
from pinkscan.config import ROOT

PAGE_TITLES = {
    "pinkscan/app/pages/home.py": "home_title",
    "pinkscan/app/pages/analyze.py": "analyze_title",
    "pinkscan/app/pages/performance.py": "perf_title",
    "pinkscan/app/pages/about.py": "about_title",
}
PAGES = list(PAGE_TITLES)


def run_page(page: str, language: str = "en") -> AppTest:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    app.session_state["language"] = language
    app.run()
    if page != PAGES[0]:
        app.switch_page(page).run()
    assert not app.exception, [e.value for e in app.exception]
    return app


def html(app: AppTest) -> str:
    """All markup rendered through ``st.html`` (the design-system components)."""
    return "".join(element.proto.body for element in app.get("html"))


@pytest.mark.parametrize("language", ["en", "fr"])
@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_in_both_languages(page, language):
    title = STRINGS[PAGE_TITLES[page]][language]
    assert escape(title) in html(run_page(page, language))


def test_toolbar_switches_language_and_theme():
    app = run_page(PAGES[0])
    assert "ps-theme-light" in html(app)
    app.button(key="ps-theme").click().run()
    assert "ps-theme-dark" in html(app)
    app.button(key="ps-language").click().run()
    assert "Dans l&#x27;application" in html(app)
    assert app.button(key="ps-language").label == "EN"


def test_sample_image_produces_a_scored_output():
    app = run_page("pinkscan/app/pages/analyze.py")
    app.button(key="ps-run").click().run()
    assert not app.exception
    analysis = app.session_state["analysis"]
    assert analysis.prediction.label in {"benign", "malignant"}
    assert 0.0 <= analysis.prediction.score <= 1.0
    page = html(app)
    assert f"{analysis.prediction.score:.3f}" in page
    assert "Dataset label" in page


def test_gallery_picks_the_sample_that_is_scored():
    app = run_page("pinkscan/app/pages/analyze.py")
    app.button(key="sample-4").click().run()
    app.button(key="ps-run").click().run()
    assert not app.exception
    assert app.session_state["analysis"].image_name == "malignant_02.png"


def test_evidence_and_strength_controls_redraw_the_map():
    app = run_page("pinkscan/app/pages/analyze.py")
    app.button(key="ps-run").click().run()
    app.button_group(key="evidence").set_value("malignant").run()
    app.slider(key="strength").set_value(90).run()
    assert not app.exception
    assert app.session_state["evidence"] == "malignant"


def test_threshold_explorer_recounts_the_test_set():
    app = run_page("pinkscan/app/pages/performance.py")
    assert "<strong>66.7%</strong>" in html(app)
    app.slider[0].set_value(0.0).run()
    assert not app.exception
    assert "<strong>100.0%</strong><span>Sensitivity" in html(app)


def test_new_analysis_returns_to_the_input_view():
    app = run_page("pinkscan/app/pages/analyze.py")
    app.button(key="ps-run").click().run()
    next(b for b in app.button if b.label == "New analysis").click().run()
    assert "analysis" not in app.session_state
    assert len(app.session_state["history"]) == 1


def test_invalid_upload_shows_a_message_instead_of_crashing():
    app = run_page("pinkscan/app/pages/analyze.py")
    app.button_group(key="image_source").set_value("upload").run()
    app.file_uploader[0].upload("scan.png", b"definitely not a png", "image/png").run()
    assert not app.exception
    assert "could not be read as an image" in app.error[0].value
    assert app.button(key="ps-run").disabled


def repository_files() -> set[Path]:
    skip = {".venv", ".git", ".pytest_cache", ".ruff_cache", "__pycache__"}
    return {p for p in ROOT.rglob("*") if p.is_file() and not skip & set(p.parts)}


def test_valid_upload_is_scored_and_kept_only_in_session(ultrasound_like):
    files_before = repository_files()
    app = run_page("pinkscan/app/pages/analyze.py")
    app.button_group(key="image_source").set_value("upload").run()
    app.file_uploader[0].upload("scan.png", png_bytes(ultrasound_like), "image/png").run()
    app.button(key="ps-run").click().run()
    assert not app.exception
    assert app.session_state["analysis"].image_name == "scan.png"
    assert [entry["image"] for entry in app.session_state["history"]][-1] == "scan.png"
    assert repository_files() == files_before, "the app must not write files"
