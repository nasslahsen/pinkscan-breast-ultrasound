"""Model performance: test metrics, threshold, data split, curves and limitations."""

from html import escape

import streamlit as st

from pinkscan.app import charts
from pinkscan.app.components import (
    card,
    facts,
    kpi,
    page_header,
    render,
    score_strip,
    section_title,
    table,
    terms,
)
from pinkscan.app.state import (
    class_name,
    dark_mode,
    get_evaluation,
    get_test_scores,
    get_training_history,
    t,
)
from pinkscan.core.evaluation import confusion_at, interval, percent

PLOT_CONFIG = {"displayModeBar": False}

evaluation = get_evaluation()
dataset, split = evaluation["dataset"], evaluation["split"]
threshold, test = evaluation["threshold"], evaluation["test"]
dark = dark_mode()


def chart_card(key: str, title: str, figure) -> None:
    with st.container(key=f"ps-card-{key}"):
        render(f'<div class="ps-card-title">{escape(title)}</div>')
        st.plotly_chart(figure, config=PLOT_CONFIG, theme=None)


render(page_header(t("perf_title")))

render(section_title(t("perf_test_title", n=test["n_images"])))
tiles = [
    ("sensitivity", True),
    ("specificity", True),
    ("ppv", True),
    ("npv", True),
    ("auc", False),
]
for column, (key, as_percent) in zip(st.columns(5), tiles, strict=True):
    entry = test[key]
    value = percent(entry["value"]) if as_percent else f"{entry['value']:.2f}"
    low, high = interval(entry, as_percent)
    tooltip = t(f"{key}_help") if key in ("sensitivity", "specificity", "auc") else ""
    with column:
        render(kpi(value, t(key), t("ci", low=low, high=high), tooltip))

matrix_col, roc_col = st.columns(2)
with matrix_col:
    chart_card(
        "confusion",
        t("confusion_title"),
        charts.confusion_matrix(
            test["confusion"],
            (class_name("benign"), class_name("malignant")),
            (t("true_label"), t("predicted_label")),
            dark,
        ),
    )
with roc_col:
    operating_point = (1 - test["specificity"]["value"], test["sensitivity"]["value"])
    chart_card(
        "roc",
        t("roc_title"),
        charts.roc_curve(
            test["fpr"],
            test["tpr"],
            operating_point,
            {
                "curve": "ROC",
                "operating_point": t("roc_operating_point"),
                "x": t("fpr"),
                "y": t("tpr"),
            },
            dark,
        ),
    )

render(section_title(t("explore_title")))
with st.container(key="ps-card-explore"):
    chosen = st.slider(
        t("explore_slider"),
        0.0,
        1.0,
        round(threshold["value"], 3),
        step=0.005,
        format="%.3f",
        label_visibility="collapsed",
    )
    scores = get_test_scores()
    counts = confusion_at(scores, chosen)
    malignant, benign = counts["tp"] + counts["fn"], counts["tn"] + counts["fp"]
    render(
        score_strip(
            scores,
            chosen,
            {name: class_name(name).capitalize() for name in ("malignant", "benign")},
            f"{chosen:.3f}",
        ),
        facts(
            [
                (t("sensitivity"), percent(counts["tp"] / malignant)),
                (t("specificity"), percent(counts["tn"] / benign)),
                (t("explore_missed", total=malignant), str(counts["fn"])),
                (t("explore_flagged", total=benign), str(counts["fp"])),
            ]
        ),
    )

render(section_title(t("perf_data_title", n=dataset["images"])))
data_col, threshold_col = st.columns(2)
with data_col:
    render(
        table(
            [t("col_split"), t("col_images"), t("col_groups")],
            [
                [
                    t(f"split_{name}"),
                    f"{counts['benign']['images']} / {counts['malignant']['images']}",
                    str(counts["benign"]["groups"] + counts["malignant"]["groups"]),
                ]
                for name, counts in split["counts"].items()
            ],
            numeric=[1, 2],
        )
    )
with threshold_col:
    validation = threshold["validation"]
    render(
        table(
            [t("perf_threshold_title"), f"{threshold['value']:.3f}"],
            [
                [t("min_sensitivity"), percent(threshold["min_sensitivity"], 0)],
                [t("val_sensitivity"), percent(validation["sensitivity"]["value"])],
                [t("val_specificity"), percent(validation["specificity"]["value"])],
            ],
            numeric=[1],
        )
    )

render(section_title(t("history_chart_title")))
history = get_training_history()
curve_labels = {
    "train": t("split_train"),
    "validation": t("split_validation"),
    "x": t("epoch"),
    "finetune": t("finetune"),
}
auc_col, loss_col = st.columns(2)
with auc_col:
    chart_card(
        "auc", "AUC", charts.training_curves(history, "auc", {**curve_labels, "y": "AUC"}, dark)
    )
with loss_col:
    chart_card(
        "loss", "Loss", charts.training_curves(history, "loss", {**curve_labels, "y": "Loss"}, dark)
    )

render(
    section_title(t("limitations_title")),
    card(
        None,
        terms(t("limitations_body", above=evaluation["leakage_audit"]["test_images_above_0.90"])),
    ),
)
