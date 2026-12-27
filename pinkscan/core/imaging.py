"""Image loading and the single preprocessing path used for training and inference."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from pinkscan.config import IMAGE_SIZE, MAX_UPLOAD_BYTES, MIN_IMAGE_SIDE


class InvalidImageError(ValueError):
    """Raised when an input cannot be used; ``reason`` is an i18n key for the UI."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def load_image(data: bytes) -> Image.Image:
    """Decode and validate raw bytes, returning an RGB image.

    Raises:
        InvalidImageError: if the file is too large, not an image, or too small.
    """
    if len(data) > MAX_UPLOAD_BYTES:
        raise InvalidImageError("error_too_large")
    try:
        image = Image.open(BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("error_not_an_image") from exc

    if min(image.size) < MIN_IMAGE_SIDE:
        raise InvalidImageError("error_too_small")
    return ImageOps.exif_transpose(image).convert("RGB")


def load_image_file(path: Path) -> Image.Image:
    """Read ``path`` and validate it exactly like an upload."""
    return load_image(path.read_bytes())


def to_model_input(image: Image.Image) -> np.ndarray:
    """Resize to the network input size; pixel values stay in [0, 255].

    Intensity rescaling happens inside the saved model, so this function is the
    whole preprocessing contract between training and inference.
    """
    resized = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)
