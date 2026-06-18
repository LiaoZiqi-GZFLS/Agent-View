"""Tests for the perception module."""

from PIL import Image, ImageDraw, ImageFont
import pytest

from agent_controller.perception.screenshot import ScreenshotCapture
from agent_controller.perception.window import WindowInfo, get_active_window, get_screen_size
from agent_controller.perception.ocr import OCRResult, EasyOCREngine, PaddleOCREngine, get_ocr_engine
from agent_controller.perception.detector import UIDetector, UIElement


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


def test_ocr_recognizes_text_in_image():
    img = Image.new("RGB", (200, 60), color="white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except Exception:
        font = ImageFont.load_default()
    draw.text((10, 15), "Hello", fill="black", font=font)

    engine = EasyOCREngine()
    results = engine.recognize(img)

    assert len(results) > 0
    assert isinstance(results[0], OCRResult)
    texts = [r.text.lower() for r in results]
    assert any("hello" in t for t in texts)


def test_get_ocr_engine_factory():
    engine = get_ocr_engine()
    assert isinstance(engine, EasyOCREngine)

    engine_paddle = get_ocr_engine("paddleocr")
    assert isinstance(engine_paddle, PaddleOCREngine)


def test_mock_detector_finds_button():
    img = Image.new("RGB", (300, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 150, 100], fill="blue")

    detector = UIDetector(backend="mock")
    elements = detector.detect(img)

    assert len(elements) == 2
    assert isinstance(elements[0], UIElement)
    assert elements[0].type == "button"
    assert elements[1].type == "input"
    for el in elements:
        assert len(el.bbox) == 4
        left, top, width, height = el.bbox
        assert all(isinstance(v, int) for v in el.bbox)
        assert left >= 0 and top >= 0 and width >= 0 and height >= 0
        assert left + width <= img.width
        assert top + height <= img.height


def test_unsupported_backend_raises():
    detector = UIDetector(backend="not_a_backend")
    img = Image.new("RGB", (100, 100), color="white")
    with pytest.raises(NotImplementedError):
        detector.detect(img)
