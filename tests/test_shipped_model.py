"""Checks on the committed model and reports, under the pinned TensorFlow/Keras versions.

These load the real model file, so they fail if the environment cannot read it,
if it differs from the model that was evaluated, or if the reported metrics
were not computed with the app's decision rule.
"""

import csv
import json
import re

import keras
import numpy as np
import pytest
import tensorflow as tf

from pinkscan.app.state import get_samples
from pinkscan.config import (
    BACKBONE_LAYER,
    CLASSIFIER_LAYER,
    CROSS_VALIDATION_PATH,
    DATASET,
    EXTERNAL_TEST_PATH,
    MODEL_PATH,
    MODELS_DIR,
    POOL_LAYER,
    RESCALE_LAYER,
    ROOT,
    SAMPLES_DIR,
    TEST_PREDICTIONS_PATH,
)
from pinkscan.core.evaluation import confusion_at, load_evaluation, load_test_scores
from pinkscan.core.gradcam import compute_gradcam, overlay
from pinkscan.core.imaging import load_image_file, to_model_input
from pinkscan.core.inference import load_model, predict, score_batch
from pinkscan.core.results_table import render, render_wider, replace_block
from pinkscan.training.metrics import screening_metrics


@pytest.fixture(scope="module")
def model():
    return load_model()


@pytest.fixture(scope="module")
def evaluation():
    return load_evaluation()


@pytest.fixture(scope="module")
def test_predictions():
    with open(TEST_PREDICTIONS_PATH, encoding="utf-8") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def test_threshold_explorer_matches_the_published_counts(evaluation):
    counts = confusion_at(load_test_scores(), evaluation["threshold"]["value"])
    assert counts == evaluation["test"]["confusion"]


def test_model_was_saved_by_the_pinned_versions(evaluation):
    assert evaluation["model"]["tensorflow"] == tf.__version__
    assert evaluation["model"]["keras"] == keras.__version__


def test_model_has_the_layers_gradcam_needs(model):
    for name in (RESCALE_LAYER, BACKBONE_LAYER, POOL_LAYER, CLASSIFIER_LAYER):
        model.get_layer(name)
    assert model.output_shape == (None, 1)
    assert getattr(model, "optimizer", None) is None, "the file should hold no optimizer state"


def test_shipped_samples_score_exactly_as_evaluated(model, test_predictions):
    """Proves the committed model file is the one that produced the reported metrics."""
    samples = get_samples()
    assert {s["label"] for s in samples} == {"benign", "malignant"}
    for sample in samples:
        image = load_image_file(SAMPLES_DIR / sample["file"])
        row = test_predictions[sample["source_file"]]
        assert row["label"] == sample["label"]
        score = score_batch(model, to_model_input(image)[np.newaxis])[0]
        assert score == pytest.approx(float(row["score"]), abs=1e-4), sample["file"]


def test_reported_test_metrics_use_the_app_decision_rule(evaluation, test_predictions):
    rows = list(test_predictions.values())
    y = np.array([row["label"] == "malignant" for row in rows])
    scores = np.array([float(row["score"]) for row in rows])
    recomputed = screening_metrics(y, scores, evaluation["threshold"]["value"])
    assert recomputed["confusion"] == evaluation["test"]["confusion"]
    assert len(rows) == evaluation["test"]["n_images"]


def test_threshold_was_not_chosen_on_the_test_set(evaluation):
    assert "validation" in evaluation["threshold"]["rule"]
    assert evaluation["threshold"]["validation"]["threshold"] == evaluation["threshold"]["value"]


def test_gradcam_path_reproduces_the_model_output(model):
    sample = get_samples()[0]
    image = load_image_file(SAMPLES_DIR / sample["file"])
    prediction = predict(model, image, threshold=0.5)
    batch = tf.convert_to_tensor(to_model_input(image)[np.newaxis])
    features = model.get_layer(BACKBONE_LAYER)(model.get_layer(RESCALE_LAYER)(batch))
    manual = model.get_layer(CLASSIFIER_LAYER)(model.get_layer(POOL_LAYER)(features))
    assert float(manual[0, 0]) == pytest.approx(prediction.score, abs=1e-5)

    cam = compute_gradcam(model, image, prediction.label)
    assert cam.shape == (7, 7) and cam.min() >= 0 and cam.max() <= 1
    assert overlay(image, cam).size == image.size


def test_reports_contain_no_local_paths():
    local_path = re.compile(r"[A-Za-z]:\\|/home/|/Users/|/tmp/")
    reports = [*MODELS_DIR.glob("*.json"), *MODELS_DIR.glob("*.csv"), SAMPLES_DIR / "samples.json"]
    for path in reports:
        assert not local_path.search(path.read_text(encoding="utf-8")), path.name


def test_model_file_is_where_the_app_expects_it():
    assert MODEL_PATH.exists()
    json.loads((SAMPLES_DIR / "samples.json").read_text(encoding="utf-8"))


def test_published_results_match_the_evaluation(evaluation):
    page = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    assert render(evaluation) in page, "run scripts/export_assets.py to refresh docs/results.md"


def test_published_wider_results_match_the_reports(evaluation):
    page = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (CROSS_VALIDATION_PATH, EXTERNAL_TEST_PATH)
    ]
    assert render_wider(evaluation, *reports) in page


def test_replace_block_keeps_the_text_around_the_block(evaluation):
    document = f"intro\n{render(evaluation)}\nend"
    assert replace_block(document, render(evaluation)) == document


def test_evaluation_credits_match_the_config(evaluation):
    for key, value in DATASET.items():
        assert evaluation["dataset"][key] == value, key


def test_readme_numbers_match_the_reports(evaluation):
    page = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    external = json.loads(EXTERNAL_TEST_PATH.read_text(encoding="utf-8"))
    for report, name in ((evaluation["test"], "Final test"), (external, "Brazil")):
        found, cleared = report["sensitivity"], report["specificity"]
        assert (
            f"| {name} | {found['k']:,} of {found['n']:,} | {cleared['k']:,} of {cleared['n']:,} "
            f"| {report['auc']['value']:.2f} |"
        ) in page
    assert f"once on {evaluation['test']['n_images']} images" in page
    assert f"{external['images']:,} images from Brazil" in page
    assert f"At {evaluation['test']['threshold']:.3f} or above" in page
