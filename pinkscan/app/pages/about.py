"""About: author, data handling, tools, data credits and references."""

import streamlit as st

from pinkscan.app.components import (
    card,
    page_header,
    pills,
    references,
    render,
    section_title,
    terms,
    text,
)
from pinkscan.app.state import t
from pinkscan.config import DATASET

TECH_STACK = [
    "Python 3.12",
    "Streamlit",
    "TensorFlow / Keras",
    "NumPy",
    "Pillow",
    "Plotly",
    "fpdf2",
]
REFERENCES = [
    (
        "Aumente-Maestro C., Díez J., Remeseiro B. (2025).",
        "A multi-task framework for breast cancer segmentation and classification in "
        "ultrasound imaging. Comput. Methods Programs Biomed. 260:108540.",
        DATASET["curation_doi"],
    ),
    (
        "Al-Dhabyani W. et al. (2020).",
        "Dataset of breast ultrasound images. Data in Brief 28:104863.",
        DATASET["source_doi"],
    ),
    (
        "Sandler M. et al. (2018).",
        "MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR 2018.",
        "10.1109/CVPR.2018.00474",
    ),
    (
        "Selvaraju R. R. et al. (2017).",
        "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. "
        "ICCV 2017.",
        "10.1109/ICCV.2017.74",
    ),
]

render(page_header(t("about_title"), t("about_body")))

privacy_col, stack_col = st.columns(2)
with privacy_col:
    render(section_title(t("about_privacy_title")), card(None, terms(t("about_privacy_body"))))
with stack_col:
    render(section_title(t("about_stack_title")), card(None, pills(TECH_STACK)))

render(section_title(t("about_data_title")))
curated_col, source_col = st.columns(2)
with curated_col:
    render(
        card(
            DATASET["name"],
            text(
                t(
                    "about_curated_body",
                    curators=DATASET["curators"],
                    license=DATASET["license"],
                    url=DATASET["url"],
                    doi=DATASET["doi"],
                )
            ),
        )
    )
with source_col:
    render(
        card(
            "BUSI",
            text(t("about_busi_body", url=f"https://doi.org/{DATASET['source_doi']}")),
        )
    )

render(section_title(t("about_references_title")), card(None, references(REFERENCES)))
