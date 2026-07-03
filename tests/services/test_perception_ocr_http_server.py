import base64
import io
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from agent_controller.services.perception_ocr.http_server import app
from agent_controller.services.perception_ocr.schema import (
    OcrRecognizeRequest,
    OcrRecognizeResponse,
    OcrResultItem,
)


def _b64_white_png():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.fixture
def client():
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_backends(client):
    r = client.get("/backends")
    assert r.status_code == 200
    assert r.json()["backends"] == ["paddleocr", "easyocr", "tesseract"]


def test_recognize(client):
    resp = OcrRecognizeResponse(
        results=[OcrResultItem(text="hi", bbox=(1, 2, 3, 4), confidence=0.95)]
    )
    with patch(
        "agent_controller.services.perception_ocr.http_server.engine.recognize",
        return_value=resp,
    ):
        r = client.post(
            "/recognize", json=OcrRecognizeRequest(image=_b64_white_png()).model_dump()
        )
    assert r.status_code == 200
    assert r.json()["results"][0]["text"] == "hi"
    assert r.json()["results"][0]["bbox"] == [1, 2, 3, 4]
