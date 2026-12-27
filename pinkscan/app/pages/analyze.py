"""Run the model on a sample or uploaded image and show its score and Grad-CAM map.

Before a run the page shows the image source and the image. After "Run the model" it
shows the output, which stays in this browser session's memory until "New analysis".
"""

import pandas as pd
import streamlit as st

from pinkscan.app.components import (
    card,
    colorbar,
    page_header,
    render,
    result_panel,
    score_strip,
    section_title,
    table,
    text,
)
from pinkscan.app.report import build_pdf
from pinkscan.app.state import (
    Analysis,
    analyse,
    class_name,
    clear_history,
    get_evaluation,
    get_samples,
    get_test_scores,
    lang,
    record_result,
    session_history,
    t,
)
from pinkscan.config import MAX_UPLOAD_BYTES, SAMPLES_DIR, UPLOAD_TYPES
from pinkscan.core.imaging import InvalidImageError, load_image, load_image_file

ANALYSIS_KEY = "analysis"
SAMPLE_KEY = "sample"

evaluation = get_evaluation()
threshold = evaluation["threshold"]["value"]


def run(image_name: str, image, known_label: str | None) -> None:
    analysis = analyse(image_name, image, known_label)
    st.session_state[ANALYSIS_KEY] = analysis
    st.session_state.pop("evidence", None)  # start from the class the model chose
    record_result(image_name, analysis.prediction)


def new_analysis() -> None:
    st.session_state.pop(ANALYSIS_KEY, None)


def sample_gallery() -> dict:
    """Clickable thumbnails of the bundled samples; returns the selected one."""
    samples = {sample["file"]: sample for sample in get_samples()}
    selected = st.session_state.setdefault(SAMPLE_KEY, next(iter(samples)))
    with st.container(key="ps-gallery"):
        columns = [*st.columns(3), *st.columns(3)]
    for index, (file, sample) in enumerate(samples.items()):
        state = "on" if file == selected else "off"
        number = file.removesuffix(".png").split("_")[-1].lstrip("0")
        with columns[index], st.container(key=f"ps-sample-{state}-{index}"):
            st.image(str(SAMPLES_DIR / file), width="stretch")
            st.button(
                f"{class_name(sample['label']).capitalize()} {number}",
                key=f"sample-{index}",
                on_click=st.session_state.update,
                args=({SAMPLE_KEY: file},),
            )
    return samples[selected]


def input_view() -> None:
    image = image_name = known_label = None
    source_col, preview_col = st.columns(2)
    with source_col, st.container(key="ps-source"):
        source = st.segmented_control(
            t("source_label"),
            options=["sample", "upload"],
            format_func=lambda option: t(f"source_{option}"),
            default="sample",
            required=True,
            key="image_source",
            label_visibility="collapsed",
            width="stretch",
        )
        if source == "sample":
            sample = sample_gallery()
            image = load_image_file(SAMPLES_DIR / sample["file"])
            image_name, known_label = sample["file"], sample["label"]
        else:
            uploaded = st.file_uploader(
                t("upload_label"),
                type=list(UPLOAD_TYPES),
                max_upload_size=MAX_UPLOAD_BYTES // 2**20,
                label_visibility="collapsed",
            )
            render(text(t("upload_note")))
            if uploaded is not None:
                try:
                    image = load_image(uploaded.getvalue())
                    image_name = uploaded.name
                except InvalidImageError as error:
                    st.error(t(error.reason))
        st.button(
            t("run_model"),
            key="ps-run",
            type="primary",
            width="stretch",
            disabled=image is None,
            on_click=run,
            args=(image_name, image, known_label),
        )
    with preview_col, st.container(key="ps-frame-preview"):
        if image is None:
            render('<div class="ps-empty"></div>')
        else:
            st.image(image, width="stretch")


def result_view(analysis: Analysis) -> None:
    prediction = analysis.prediction
    label = prediction.label
    original_col, gradcam_col = st.columns(2)
    with original_col, st.container(key="ps-frame-image"):
        render(section_title(t("image_original")))
        st.image(analysis.image, width="stretch")
    with gradcam_col:
        gradcam = st.container(key="ps-frame-gradcam")

    with st.container(key="ps-card-controls"):
        target_col, strength_col, scale_col = st.columns(3)
        target = target_col.segmented_control(
            t("evidence_label"),
            options=["benign", "malignant"],
            format_func=class_name,
            default=label,
            required=True,
            key="evidence",
            width="stretch",
        )
        strength = strength_col.slider(
            t("strength_label"), 0, 100, 45, step=5, format="%d%%", key="strength"
        )
        with scale_col:
            render(colorbar(t("colorbar_label"), t("colorbar_low"), t("colorbar_high")))

    heatmap = analysis.heatmap(target, strength / 100)
    with gradcam:
        render(section_title(t("image_gradcam")))
        st.image(heatmap or analysis.image, width="stretch")
        if heatmap is None:
            st.info(t("gradcam_empty"))

    pairs = [
        (t("result_score"), f"{prediction.score:.3f}"),
        (t("result_threshold"), f"{threshold:.3f}"),
    ]
    if analysis.known_label is not None:
        agrees = analysis.known_label == label
        verdict = "result_label_match" if agrees else "result_label_mismatch"
        pairs.append((t("result_label"), t(verdict, label=class_name(analysis.known_label))))
    test = evaluation["test"]
    result_col, score_col = st.columns(2)
    with result_col:
        render(result_panel(label, class_name(label).capitalize(), pairs))
    with score_col:
        render(
            card(
                t("strip_title", n=test["n_images"]),
                score_strip(
                    get_test_scores(),
                    threshold,
                    {name: class_name(name).capitalize() for name in ("malignant", "benign")},
                    f"{threshold:.3f}",
                    (prediction.score, t("strip_marker", score=f"{prediction.score:.3f}")),
                )
                + text(t("result_context")),
            )
        )

    pdf_col, reset_col = st.columns(2)
    pdf_col.download_button(
        t("download_pdf"),
        data=build_pdf(
            analysis.image, analysis.gradcam, analysis.image_name, prediction, evaluation, lang()
        ),
        file_name="pinkscan_research_output.pdf",
        mime="application/pdf",
        on_click="ignore",
        width="stretch",
    )
    reset_col.button(t("new_analysis"), on_click=new_analysis, width="stretch")


def history_view() -> None:
    history = session_history()
    if not history:
        return
    render(section_title(t("history_title")))
    headers = [t("col_time"), t("col_image"), t("col_score"), t("col_output")]
    body = [[e["time"], e["image"], f"{e['score']:.3f}", class_name(e["label"])] for e in history]
    render(
        table(
            headers,
            reversed(body),
            numeric=[2],
            pills={class_name("benign"): "benign", class_name("malignant"): "malignant"},
        )
    )
    csv = pd.DataFrame(body, columns=headers).to_csv(index=False).encode("utf-8")
    with st.container(horizontal=True):
        st.download_button(
            t("history_download"),
            data=csv,
            file_name="pinkscan_session.csv",
            mime="text/csv",
            on_click="ignore",
        )
        st.button(t("history_clear"), on_click=clear_history)


render(page_header(t("analyze_title")))
analysis = st.session_state.get(ANALYSIS_KEY)
if analysis is None:
    input_view()
else:
    result_view(analysis)
history_view()
