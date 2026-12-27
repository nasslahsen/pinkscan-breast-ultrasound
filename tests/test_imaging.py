import numpy as np
import pytest
from conftest import png_bytes
from PIL import Image

from pinkscan.config import IMAGE_SIZE, MAX_UPLOAD_BYTES
from pinkscan.core.imaging import InvalidImageError, load_image, load_image_file, to_model_input


def test_load_image_returns_rgb(ultrasound_like):
    image = load_image(png_bytes(ultrasound_like))
    assert image.mode == "RGB"
    assert image.size == ultrasound_like.size


@pytest.mark.parametrize("mode", ["L", "RGBA", "P", "I;16"])
def test_load_image_accepts_common_modes(mode):
    image = Image.new(mode, (100, 80))
    assert load_image(png_bytes(image)).mode == "RGB"


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"not an image at all", "error_not_an_image"),
        (b"\x89PNG\r\n\x1a\n truncated", "error_not_an_image"),
        (b"", "error_not_an_image"),
        (b"0" * (MAX_UPLOAD_BYTES + 1), "error_too_large"),
    ],
    # Explicit IDs: a 10 MB parameter in the test ID overflows Windows' env-var limit.
    ids=["text", "truncated-png", "empty", "over-10-mb"],
)
def test_load_image_rejects_bad_input(data, reason):
    with pytest.raises(InvalidImageError) as error:
        load_image(data)
    assert error.value.reason == reason


def test_load_image_rejects_tiny_images():
    with pytest.raises(InvalidImageError) as error:
        load_image(png_bytes(Image.new("L", (32, 200))))
    assert error.value.reason == "error_too_small"


def test_to_model_input_shape_and_range(ultrasound_like):
    pixels = to_model_input(ultrasound_like)
    assert pixels.shape == (*IMAGE_SIZE, 3)
    assert pixels.dtype == np.float32
    assert pixels.min() >= 0 and pixels.max() <= 255
    assert pixels.max() > 1, "pixels must stay in 0-255; the model rescales internally"


def test_load_image_file_reads_from_disk(tmp_path, ultrasound_like):
    path = tmp_path / "scan.png"
    path.write_bytes(png_bytes(ultrasound_like))
    assert load_image_file(path).size == ultrasound_like.size
