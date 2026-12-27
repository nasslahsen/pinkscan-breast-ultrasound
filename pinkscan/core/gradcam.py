"""Grad-CAM (Selvaraju et al., ICCV 2017) for the PinkScan classifier.

The map shows which regions of the last convolutional feature map increased the
score for the target class. It is a coarse (7x7) attribution, not a lesion
segmentation, and it can highlight regions that are clinically irrelevant.
"""

import numpy as np
import tensorflow as tf
from matplotlib import colormaps
from PIL import Image

from pinkscan.config import BACKBONE_LAYER, CLASSIFIER_LAYER, POOL_LAYER, RESCALE_LAYER
from pinkscan.core.imaging import to_model_input
from pinkscan.core.inference import POSITIVE_LABEL

MAX_OVERLAY_SIDE = 768


def _forward_to_features(model, batch: np.ndarray):
    rescaled = model.get_layer(RESCALE_LAYER)(batch)
    return model.get_layer(BACKBONE_LAYER)(rescaled, training=False)


def _head(model, features):
    pooled = model.get_layer(POOL_LAYER)(features)
    return model.get_layer(CLASSIFIER_LAYER)(pooled)[:, 0]


def compute_gradcam(model, image: Image.Image, target: str) -> np.ndarray:
    """Return a Grad-CAM map in [0, 1] at feature-map resolution for ``target``.

    ``target`` is the class whose evidence is shown ("malignant" or "benign").
    Returns all zeros when no region increases the target score.
    """
    batch = tf.convert_to_tensor(to_model_input(image)[np.newaxis])
    with tf.GradientTape() as tape:
        features = _forward_to_features(model, batch)
        tape.watch(features)
        score = _head(model, features)
        objective = score if target == POSITIVE_LABEL else 1.0 - score
    grads = tape.gradient(objective, features)

    channel_weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(features * channel_weights, axis=-1))[0].numpy()
    peak = float(cam.max())
    return cam / peak if peak > 0 else np.zeros_like(cam)


def overlay(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a colour-mapped Grad-CAM map onto the image at its original aspect ratio."""
    base = image.convert("RGB")
    base.thumbnail((MAX_OVERLAY_SIDE, MAX_OVERLAY_SIDE))
    heat = Image.fromarray(cam.astype(np.float32)).resize(base.size, Image.Resampling.BILINEAR)
    coloured = colormaps["turbo"](np.clip(np.asarray(heat), 0.0, 1.0))[..., :3]
    heat_rgb = Image.fromarray((coloured * 255).astype(np.uint8))
    return Image.blend(base, heat_rgb, alpha)
