import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import io  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def ultrasound_like() -> Image.Image:
    """A 300x240 grayscale speckle image with a dark ellipse, standing in for a scan."""
    rng = np.random.default_rng(0)
    pixels = rng.normal(120, 30, size=(240, 300)).clip(0, 255)
    yy, xx = np.mgrid[:240, :300]
    pixels[((yy - 120) / 40) ** 2 + ((xx - 150) / 60) ** 2 < 1] = 20
    return Image.fromarray(pixels.astype(np.uint8), mode="L")
