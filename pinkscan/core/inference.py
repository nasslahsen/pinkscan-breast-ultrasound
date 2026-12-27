"""Model loading, scoring and the decision rule.

The decision rule lives here only: the app, the evaluation script and the tests
all call :func:`apply_threshold`, so the reported test metrics are computed with
exactly the rule the app shows.
"""

from dataclasses import dataclass
from pathlib import Path

import keras
import numpy as np
from PIL import Image

from pinkscan.config import MODEL_PATH
from pinkscan.core.imaging import to_model_input

POSITIVE_LABEL = "malignant"
NEGATIVE_LABEL = "benign"


def apply_threshold(scores: np.ndarray | float, threshold: float) -> np.ndarray:
    """True where the model score reaches the operating threshold (predicted malignant)."""
    return np.asarray(scores) >= threshold


@dataclass(frozen=True)
class Prediction:
    """One model output. ``score`` is the sigmoid output, not a calibrated probability."""

    score: float
    threshold: float

    @property
    def label(self) -> str:
        return POSITIVE_LABEL if apply_threshold(self.score, self.threshold) else NEGATIVE_LABEL


def load_model(path: Path = MODEL_PATH) -> keras.Model:
    return keras.saving.load_model(path, compile=False)


def score_batch(model: keras.Model, batch: np.ndarray) -> np.ndarray:
    """Return one score per image for a (N, H, W, 3) batch of 0-255 pixels."""
    return np.asarray(model.predict(batch, verbose=0), dtype=np.float64).reshape(-1)


def predict(model: keras.Model, image: Image.Image, threshold: float) -> Prediction:
    score = score_batch(model, to_model_input(image)[np.newaxis])[0]
    return Prediction(score=float(score), threshold=threshold)
