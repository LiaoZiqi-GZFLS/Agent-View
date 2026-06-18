"""Tests for the perception module."""

from PIL import Image
import pytest
from agent_controller.perception.screenshot import ScreenshotCapture


def test_capture_returns_pil_image():
    cap = ScreenshotCapture()
    img = cap.capture()
    assert isinstance(img, Image.Image)
    assert img.width > 0
    assert img.height > 0


def test_invalid_monitor_index_raises_error():
    with pytest.raises(IndexError):
        ScreenshotCapture(monitor_index=99).capture()
