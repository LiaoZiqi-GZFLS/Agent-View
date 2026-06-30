import numpy as np
import pytest
from PIL import Image, ImageDraw

from agent_controller.perception.preprocess import (
    cap_to_height,
    denoise_light,
    preprocess_for_ocr,
    scale_bbox,
)


def test_cap_to_height_scales_4k_to_1080p():
    img = Image.new("RGB", (3840, 2160), color="white")
    out, inv = cap_to_height(img, 1080)

    assert out.size == (1920, 1080)
    assert inv == pytest.approx(2.0)


def test_cap_to_height_identity_when_already_small():
    img = Image.new("RGB", (640, 480), color="white")
    out, inv = cap_to_height(img, 1080)

    assert out is img
    assert inv == 1.0


def test_cap_to_height_identity_when_max_height_zero():
    img = Image.new("RGB", (2000, 2000), color="white")
    out, inv = cap_to_height(img, 0)

    assert out is img
    assert inv == 1.0


def test_cap_to_height_preserves_aspect_for_odd_heights():
    # 2000x1500 -> 1440x1080, inv = 1500/1080 = 1.388...
    img = Image.new("RGB", (2000, 1500), color="white")
    out, inv = cap_to_height(img, 1080)

    assert out.height == 1080
    # width rounded to nearest int, within 1
    assert abs(out.width - 1440) <= 1
    assert inv == pytest.approx(1500 / 1080)


def test_denoise_light_preserves_size_and_channels():
    img = Image.new("RGB", (100, 80), color="white")
    out = denoise_light(img)

    assert out.size == img.size
    assert out.mode == "RGB"


def test_preprocess_for_ocr_returns_3channel_same_size():
    img = Image.new("RGB", (120, 60), color="white")
    out = preprocess_for_ocr(img, binarize=False)

    assert out.size == img.size
    assert out.mode == "RGB"


def test_preprocess_for_ocr_binarize_produces_binary_like_pixels():
    img = Image.new("RGB", (120, 60), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 100, 40], fill="black")

    out = preprocess_for_ocr(img, binarize=True)

    arr = np.array(out)
    # With adaptive threshold on a two-tone image, nearly every pixel is 0 or 255.
    unique = np.unique(arr)
    assert len(unique) <= 4


def test_scale_bbox_rounds_and_multiplies():
    assert scale_bbox((10, 20, 30, 40), 1.5) == (15, 30, 45, 60)
    assert scale_bbox((3, 3, 3, 3), 2.0) == (6, 6, 6, 6)


def test_scale_bbox_rounds_fractional_factor():
    assert scale_bbox((10, 20, 30, 40), 4.0 / 3.0) == (13, 27, 40, 53)


def test_scale_bbox_noop_at_factor_one():
    assert scale_bbox((7, 8, 9, 10), 1.0) == (7, 8, 9, 10)
