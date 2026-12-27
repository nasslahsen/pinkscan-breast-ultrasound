"""Read the evaluation report written by scripts/train.py and format its numbers."""

import csv
import json
from pathlib import Path

from pinkscan.config import EVALUATION_PATH, TEST_PREDICTIONS_PATH, TRAINING_HISTORY_PATH


def load_evaluation(path: Path = EVALUATION_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_training_history(path: Path = TRAINING_HISTORY_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_test_scores(path: Path = TEST_PREDICTIONS_PATH) -> list[tuple[str, float]]:
    """(dataset label, model score) for every test image."""
    with path.open(encoding="utf-8", newline="") as file:
        return [(row["label"], float(row["score"])) for row in csv.DictReader(file)]


def confusion_at(scores: list[tuple[str, float]], threshold: float) -> dict[str, int]:
    """Confusion counts when scores at or above ``threshold`` are called malignant."""
    counts = {"tp": 0, "fn": 0, "fp": 0, "tn": 0}
    for label, score in scores:
        flagged = score >= threshold
        if label == "malignant":
            counts["tp" if flagged else "fn"] += 1
        else:
            counts["fp" if flagged else "tn"] += 1
    return counts


def percent(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


def interval(entry: dict, as_percent: bool = True) -> tuple[str, str]:
    """Format the lower and upper 95% bounds of a metric entry."""
    fmt = percent if as_percent else (lambda v: f"{v:.2f}")
    low, high = entry["ci95"]
    return fmt(low), fmt(high)
