import base64
import io
from unittest.mock import patch

import pytest
from PIL import Image

from agent_controller.perception.ocr import OCRResult
from agent_controller.services.perception_ocr.engine import (
    health,
    list_backends,
    recognize,
)
from agent_controller.services.perception_ocr.schema import OcrRecognizeRequest


def _b64_white_png():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_list_backends():
    resp = list_backends()
    assert resp.backends == ["paddleocr", "easyocr", "tesseract"]


def test_health():
    assert health() == {"status": "ok"}


def test_recognize_uses_mock_engine():
    fake = [OCRResult(text="hi", bbox=(1, 2, 3, 4), confidence=0.95)]
    with patch(
        "agent_controller.services.perception_ocr.engine._get_engine",
        return_value=type("E", (), {"recognize": lambda self, img: fake})(),
    ):
        resp = recognize(OcrRecognizeRequest(image=_b64_white_png()))
    assert len(resp.results) == 1
    assert resp.results[0].text == "hi"
    assert resp.results[0].bbox == (1, 2, 3, 4)


def test_recognize_decodes_image():
    captured = {}

    class FakeEngine:
        def recognize(self, image):
            captured["size"] = image.size
            captured["mode"] = image.mode
            return []

    with patch(
        "agent_controller.services.perception_ocr.engine._get_engine",
        return_value=FakeEngine(),
    ):
        recognize(OcrRecognizeRequest(image=_b64_white_png()))
    assert captured["size"] == (32, 32)
    assert captured["mode"] == "RGB"
