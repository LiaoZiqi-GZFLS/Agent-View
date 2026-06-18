"""Tests for the perception module."""

from PIL import Image
import pytest
from agent_controller.perception.screenshot import ScreenshotCapture
from agent_controller.perception.window import WindowInfo, get_active_window, get_screen_size


def test_capture_returns_pil_image():
    cap = ScreenshotCapture()
    img = cap.capture()
    assert isinstance(img, Image.Image)
    assert img.width > 0
    assert img.height > 0


def test_get_screen_size_returns_positive_tuple():
    w, h = get_screen_size()
    assert isinstance(w, int) and w > 0
    assert isinstance(h, int) and h > 0


def test_get_active_window_returns_window_info():
    info = get_active_window()
    assert isinstance(info, WindowInfo)
    assert isinstance(info.title, str)
    assert len(info.rect) == 4
    left, top, width, height = info.rect
    assert isinstance(left, int)
    assert isinstance(top, int)
    assert isinstance(width, int) and width >= 0
    assert isinstance(height, int) and height >= 0
