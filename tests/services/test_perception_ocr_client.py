import io
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from agent_controller.services.perception_ocr.client import (
    HttpOcrClient,
    McpOcrClient,
    OcrServiceError,
    create_client,
)


def _white_image():
    return Image.new("RGB", (32, 32), "white")


def test_create_client_mcp_requires_mcp_client():
    with pytest.raises(OcrServiceError):
        create_client("mcp")


def test_create_client_unknown_mode():
    with pytest.raises(OcrServiceError):
        create_client("unknown")


def test_mcp_client_parses_response():
    mcp = MagicMock()
    mcp.call_tool_sync.return_value = {
        "content": [
            {
                "type": "text",
                "text": '[{"text": "hi", "bbox": [1, 2, 3, 4], "confidence": 0.9}]',
            }
        ]
    }
    client = McpOcrClient(mcp)
    resp = client.recognize(_white_image())
    assert resp.results[0].text == "hi"
    assert resp.results[0].bbox == (1, 2, 3, 4)
    assert mcp.call_tool_sync.call_args[0][0] == "ocr_recognize"


def test_mcp_client_empty_response_raises():
    mcp = MagicMock()
    mcp.call_tool_sync.return_value = {"content": []}
    client = McpOcrClient(mcp)
    with pytest.raises(OcrServiceError):
        client.recognize(_white_image())


def test_http_client_parses_response():
    fake_response = MagicMock()
    fake_response.raise_for_status = MagicMock()
    fake_response.json.return_value = {
        "results": [{"text": "hi", "bbox": [1, 2, 3, 4], "confidence": 0.9}]
    }
    with patch("agent_controller.services.perception_ocr.client.httpx.post", return_value=fake_response):
        client = HttpOcrClient("http://localhost:8001")
        resp = client.recognize(_white_image())
    assert resp.results[0].text == "hi"
    assert resp.results[0].bbox == (1, 2, 3, 4)
