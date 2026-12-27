"""Streamlit helpers shared by the pages: language, theme, cached resources, session history."""

import json
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import streamlit as st
from PIL import Image

from pinkscan.app.i18n import DEFAULT_LANGUAGE, LANGUAGES, translate
from pinkscan.config import SAMPLES_DIR, SAMPLES_INDEX_PATH
from pinkscan.core.evaluation import load_evaluation, load_test_scores, load_training_history
from pinkscan.core.gradcam import compute_gradcam, overlay
from pinkscan.core.imaging import load_image_file
from pinkscan.core.inference import Prediction, load_model, predict

LANGUAGE_KEY = "language"
HISTORY_KEY = "history"
DARK_KEY = "dark_mode"


def lang() -> str:
    return st.session_state.get(LANGUAGE_KEY, DEFAULT_LANGUAGE)


def t(key: str, **values) -> str:
    return translate(key, lang(), **values)


def class_name(label: str) -> str:
    return t(f"class_{label}")


def dark_mode() -> bool:
    return st.session_state.get(DARK_KEY, False)


def _switch_language() -> None:
    st.session_state[LANGUAGE_KEY] = "fr" if lang() == "en" else "en"


def _switch_theme() -> None:
    st.session_state[DARK_KEY] = not dark_mode()


def toolbar() -> None:
    """Language and theme pills, pinned to the right of the navigation bar."""
    other_language = "fr" if lang() == "en" else "en"
    with st.container(horizontal=True, key="ps-toolbar"):
        st.button(
            other_language.upper(),
            key="ps-language",
            help=LANGUAGES[other_language],
            on_click=_switch_language,
        )
        st.button(
            t("theme_light") if dark_mode() else t("theme_dark"),
            key="ps-theme",
            on_click=_switch_theme,
        )


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


@st.cache_data(show_spinner=False)
def get_evaluation() -> dict:
    return load_evaluation()


@st.cache_data(show_spinner=False)
def get_training_history() -> dict:
    return load_training_history()


@st.cache_data(show_spinner=False)
def get_test_scores() -> list[tuple[str, float]]:
    return load_test_scores()


@st.cache_data(show_spinner=False)
def get_samples() -> list[dict]:
    return json.loads(SAMPLES_INDEX_PATH.read_text(encoding="utf-8"))["samples"]


@dataclass(frozen=True)
class Analysis:
    """A model output with its Grad-CAM overlay (``None`` when the map is empty).

    ``cams`` holds the raw map for each class, to redraw the overlay on request.
    """

    image_name: str
    image: Image.Image
    prediction: Prediction
    gradcam: Image.Image | None
    known_label: str | None = None
    cams: dict[str, np.ndarray] = field(default_factory=dict)

    def heatmap(self, target: str, strength: float) -> Image.Image | None:
        """Overlay of the evidence for ``target``, or ``None`` when that map is empty."""
        cam = self.cams[target]
        return overlay(self.image, cam, strength) if cam.any() else None


def analyse(image_name: str, image: Image.Image, known_label: str | None = None) -> Analysis:
    model = get_model()
    prediction = predict(model, image, get_evaluation()["threshold"]["value"])
    cams = {target: compute_gradcam(model, image, target) for target in ("benign", "malignant")}
    cam = cams[prediction.label]
    gradcam = overlay(image, cam) if cam.any() else None
    return Analysis(image_name, image, prediction, gradcam, known_label, cams)


@st.cache_resource(show_spinner=False)
def sample_analysis(file: str) -> Analysis:
    """Model output for one bundled sample, shared across sessions."""
    label = next(s["label"] for s in get_samples() if s["file"] == file)
    return analyse(file, load_image_file(SAMPLES_DIR / file), label)


def record_result(image_name: str, prediction: Prediction) -> None:
    """Append a result to this browser session's history (memory only)."""
    st.session_state.setdefault(HISTORY_KEY, []).append(
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "image": image_name,
            "score": round(prediction.score, 4),
            "label": prediction.label,
        }
    )


def session_history() -> list[dict]:
    return st.session_state.get(HISTORY_KEY, [])


def clear_history() -> None:
    st.session_state[HISTORY_KEY] = []
