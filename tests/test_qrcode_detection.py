import io

import pytest
from PIL import Image

from agent_controller.perception.detector import UIElement
from agent_controller.perception.qrcode import detect_qrcodes

segno = pytest.importorskip("segno")


def _qr_image(data: str, scale: int = 10, border: int = 4) -> Image.Image:
    """Render a real QR code for ``data`` onto a white canvas as a PIL image."""
    qr = segno.make(data, error="h")
    buf = io.BytesIO()
    qr.save(buf, kind="png", scale=scale, border=border)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def test_detect_qrcodes_finds_code():
    payload = "https://example.com/agent-controller"
    image = _qr_image(payload)

    elements = detect_qrcodes(image)

    assert len(elements) >= 1
    elem = elements[0]
    assert isinstance(elem, UIElement)
    assert elem.type == "qrcode"
    assert elem.confidence == 0.95
    assert elem.text == payload

    left, top, width, height = elem.bbox
    assert width > 0
    assert height > 0
    assert left >= 0
    assert top >= 0


def test_detect_qrcodes_empty_image_returns_empty():
    image = Image.new("RGB", (200, 200), color="white")

    assert detect_qrcodes(image) == []


def test_detect_qrcodes_bad_input_returns_empty():
    assert detect_qrcodes(None) == []
    assert detect_qrcodes("not an image") == []
    assert detect_qrcodes(12345) == []
