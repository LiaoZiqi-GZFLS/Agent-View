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
    assert isinstance(engine, PaddleOCREngine)

    engine_easy = get_ocr_engine("easyocr")
    assert isinstance(engine_easy, EasyOCREngine)

    engine_paddle = get_ocr_engine("paddleocr")
    assert isinstance(engine_paddle, PaddleOCREngine)


def test_parse_paddle_results_3x():
    # PaddleOCR 3.x: a list of dict-like result objects with parallel arrays.
    from agent_controller.perception.ocr import _parse_paddle_results

    raw = [
        {
            "rec_texts": ["Hello", "世界"],
            "rec_scores": [0.99, 0.88],
            "rec_polys": [
                [[10, 20], [60, 20], [60, 40], [10, 40]],
                [[70, 22], [110, 22], [110, 44], [70, 44]],
            ],
        }
    ]
    results = _parse_paddle_results(raw)
    assert len(results) == 2
    assert all(isinstance(r, OCRResult) for r in results)
    assert results[0].text == "Hello"
    assert results[0].bbox == (10, 20, 50, 20)  # (x,y,w,h) from polygon
    assert results[0].confidence == 0.99
    assert results[1].text == "世界"


def test_parse_paddle_results_3x_dt_polys_fallback():
    # When rec_polys is absent, dt_polys is used; missing scores default to 1.0.
    from agent_controller.perception.ocr import _parse_paddle_results

    raw = [
        {
            "rec_texts": ["A"],
            "dt_polys": [[[0, 0], [10, 0], [10, 10], [0, 10]]],
        }
    ]
    results = _parse_paddle_results(raw)
    assert len(results) == 1
    assert results[0].text == "A"
    assert results[0].bbox == (0, 0, 10, 10)
    assert results[0].confidence == 1.0


def test_parse_paddle_results_2x():
    # PaddleOCR 2.x: a nested list of [box, (text, score)] lines per image.
    from agent_controller.perception.ocr import _parse_paddle_results

    raw = [
        [
            [[[10, 20], [60, 20], [60, 40], [10, 40]], ("Hello", 0.97)],
            None,  # gracefully skipped
        ]
    ]
    results = _parse_paddle_results(raw)
    assert len(results) == 1
    assert results[0].text == "Hello"
    assert results[0].bbox == (10, 20, 50, 20)
    assert results[0].confidence == 0.97


def test_parse_paddle_results_empty():
    from agent_controller.perception.ocr import _parse_paddle_results

    assert _parse_paddle_results(None) == []
    assert _parse_paddle_results([]) == []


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
    # The detector factory rejects unknown backends at construction time.
    with pytest.raises(ValueError):
        UIDetector(backend="not_a_backend")
