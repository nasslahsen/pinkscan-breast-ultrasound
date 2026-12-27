from string import Formatter

import pytest

from pinkscan.app.i18n import LANGUAGES, STRINGS
from pinkscan.app.report import build_pdf
from pinkscan.core.inference import Prediction

OVERCLAIMS = ["detection", "reliable", "second opinion", "low risk", "high risk", "diagnostic tool"]


def fields(text: str) -> set[str]:
    return {name for _, name, _, _ in Formatter().parse(text) if name}


@pytest.mark.parametrize("key", sorted(STRINGS))
def test_every_string_has_all_languages_and_the_same_placeholders(key):
    assert set(STRINGS[key]) == set(LANGUAGES)
    assert fields(STRINGS[key]["en"]) == fields(STRINGS[key]["fr"])


def test_copy_avoids_overclaiming_phrases():
    for key, text in STRINGS.items():
        for phrase in OVERCLAIMS:
            assert phrase not in text["en"].lower(), f"{key}: '{phrase}'"


@pytest.mark.parametrize("key", [k for k in STRINGS if k.startswith("pdf_")])
def test_pdf_strings_fit_the_builtin_pdf_fonts(key):
    for text in STRINGS[key].values():
        text.encode("latin-1")


@pytest.mark.parametrize("lang", list(LANGUAGES))
def test_pdf_builds_in_every_language(lang, ultrasound_like):
    evaluation = {
        "model": {"tensorflow": "2.21.0", "keras": "3.15.1"},
        "test": {
            "sensitivity": {"value": 0.9},
            "specificity": {"value": 0.8},
            "auc": {"value": 0.91},
            "n_images": 120,
        },
    }
    pdf = build_pdf(
        ultrasound_like.convert("RGB"),
        None,
        "scan-日本語.png",
        Prediction(0.7, 0.5),
        evaluation,
        lang,
    )
    assert pdf.startswith(b"%PDF")
