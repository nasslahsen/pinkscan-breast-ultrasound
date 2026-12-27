import numpy as np
import pytest

from pinkscan.core.inference import Prediction, apply_threshold
from pinkscan.training.metrics import (
    bootstrap_auc_interval,
    screening_metrics,
    select_threshold,
    wilson_interval,
)


def test_decision_rule_includes_the_threshold():
    assert apply_threshold(0.5, 0.5)
    assert not apply_threshold(0.4999, 0.5)
    assert Prediction(0.5, 0.5).label == "malignant"
    assert Prediction(0.2, 0.5).label == "benign"


def test_wilson_interval_matches_reference_values():
    # Reference: 31/66 -> (0.354, 0.588); 31/32 -> (0.843, 0.994)
    assert wilson_interval(31, 66) == pytest.approx((0.354, 0.588), abs=1e-3)
    assert wilson_interval(31, 32) == pytest.approx((0.843, 0.994), abs=1e-3)
    assert wilson_interval(0, 10)[0] == pytest.approx(0.0, abs=1e-12)


def test_screening_metrics_counts():
    y = np.array([1, 1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.6, 0.2, 0.7, 0.3, 0.1, 0.05])
    result = screening_metrics(y, scores, threshold=0.5)
    assert result["confusion"] == {"tp": 2, "fn": 1, "fp": 1, "tn": 3}
    assert result["sensitivity"]["value"] == pytest.approx(2 / 3)
    assert result["specificity"]["value"] == pytest.approx(3 / 4)
    assert result["ppv"]["value"] == pytest.approx(2 / 3)
    assert result["npv"]["value"] == pytest.approx(3 / 4)


def test_select_threshold_maximises_specificity_under_sensitivity_constraint():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    scores = np.array([0.95, 0.8, 0.6, 0.3, 0.7, 0.4, 0.2, 0.1])
    assert select_threshold(y, scores, min_sensitivity=0.75) == pytest.approx(0.6)
    assert select_threshold(y, scores, min_sensitivity=1.0) == pytest.approx(0.3)


def test_bootstrap_auc_interval_contains_point_estimate():
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1], 40)
    scores = np.concatenate([rng.normal(0.3, 0.15, 40), rng.normal(0.65, 0.15, 40)])
    groups = np.arange(80) // 2
    low, high = bootstrap_auc_interval(y, scores, groups, n_boot=300)
    point = np.mean(scores[y == 1][:, None] > scores[y == 0][None, :])
    assert 0.5 < low <= point <= high <= 1.0


def test_wilson_interval_is_nan_without_observations():
    low, high = wilson_interval(0, 0)
    assert np.isnan(low) and np.isnan(high)


def test_wilson_interval_stays_within_unit_range():
    low, high = wilson_interval(5, 5)
    assert 0.0 <= low <= high <= 1.0
