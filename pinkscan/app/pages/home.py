"""Overview: held-out test results and the main features."""

import streamlit as st

from pinkscan.app.components import (
    bento,
    dot_stat,
    feature,
    features,
    hero,
    picture,
    render,
    roc_stat,
    rows,
    scanner,
    score_strip,
    section_title,
)
from pinkscan.app.state import (
    class_name,
    get_evaluation,
    get_samples,
    get_test_scores,
    sample_analysis,
    t,
)
from pinkscan.core.evaluation import percent

HERO_SAMPLE = "malignant_02.png"

evaluation = get_evaluation()
test = evaluation["test"]
threshold = evaluation["threshold"]["value"]
confusion = test["confusion"]
preview = sample_analysis(HERO_SAMPLE)
samples = [sample_analysis(sample["file"]) for sample in get_samples()]


with st.container(key="ps-hero"):
    intro, scan = st.columns(2, vertical_alignment="center")
    with intro:
        render(hero(t("home_title"), t("home_lead")))
        with st.container(key="ps-cta", horizontal=True):
            with st.container(key="ps-cta-primary", width="content"):
                st.page_link("pinkscan/app/pages/analyze.py", label=t("home_cta"))
            st.page_link("pinkscan/app/pages/performance.py", label=t("home_cta_performance"))
    with scan:
        render(
            scanner(
                preview.image,
                preview.gradcam or preview.image,
                t("home_scan_alt"),
                [
                    class_name(preview.prediction.label).capitalize(),
                    f"{preview.prediction.score:.3f}",
                ],
            )
        )

malignant = confusion["tp"] + confusion["fn"]
benign = confusion["tn"] + confusion["fp"]
render(
    section_title(t("home_results_title", n=test["n_images"])),
    bento(
        roc_stat(
            f"{test['auc']['value']:.2f}",
            t("auc"),
            zip(test["fpr"], test["tpr"], strict=True),
            t("auc_help"),
        ),
        dot_stat(
            percent(test["sensitivity"]["value"]),
            t("sensitivity"),
            confusion["tp"],
            malignant,
            t("home_dots_malignant", n=confusion["tp"], total=malignant),
            t("sensitivity_help"),
        ),
        dot_stat(
            percent(test["specificity"]["value"]),
            t("specificity"),
            confusion["tn"],
            benign,
            t("home_dots_benign", n=confusion["tn"], total=benign),
            t("specificity_help"),
        ),
    ),
)

evidence = "".join(
    picture(preview.heatmap(target, 0.45) or preview.image, class_name(target).capitalize())
    for target in ("malignant", "benign")
)
fade = "".join(picture(image) for image in (preview.image, preview.heatmap("malignant", 0.75)))
log = rows([(sample.image_name, f"{sample.prediction.score:.3f}") for sample in samples[-3:]])
report = (
    f'<div class="ps-page">{picture(preview.image)}'
    f"{picture(preview.gradcam or preview.image)}<i></i><i></i></div>"
)
render(
    section_title(t("home_features_title")),
    features(
        feature("evidence", t("feature_evidence"), evidence),
        feature(
            "threshold",
            t("feature_threshold"),
            score_strip(
                get_test_scores(),
                threshold,
                {name: class_name(name).capitalize() for name in ("malignant", "benign")},
                f"{threshold:.3f}",
            ),
        ),
        feature("fade", t("feature_fade"), fade),
        feature("report", t("feature_report"), report),
        feature("log", t("feature_log"), log),
    ),
)
