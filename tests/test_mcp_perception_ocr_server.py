"""Tests for the perception_ocr MCP server.

Server subprocess startup is exercised for metadata tools only; recognition is
tested by calling the async handler directly in-process so the engine can be
mocked without crossing the process boundary.
"""
import base64
import io
import json
import sys
from unittest.mock import patch

import pytest
from PIL import Image

from agent_controller.mcp.client import McpClient
from agent_controller.perception.ocr import OCRResult
from agent_controller.services.perception_ocr import engine as ocr_engine
from agent_controller.services.perception_ocr import mcp_server as ocr_server


@pytest.fixture
def ocr_server_cmd():
    return [sys.executable, "-m", "agent_controller.mcp.servers.perception_ocr_server"]


@pytest.fixture
def sample_b64():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.mark.asyncio
async def test_server_lists_tools(ocr_server_cmd):
    client = McpClient("perception_ocr")
    await client.connect(ocr_server_cmd)
    try:
        tools = await client.list_tools()
        names = {t["name"] for t in tools}
        assert names == {"ocr_recognize", "ocr_list_backends", "ocr_health"}
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_ocr_recognize_handler_returns_json_results(sample_b64):
    fake_result = [OCRResult(text="hello", bbox=(10, 20, 30, 40), confidence=0.95)]
    fake_engine = type("E", (), {"recognize": lambda self, image: fake_result})()

    with patch.object(ocr_engine, "_get_engine", return_value=fake_engine):
        response = await ocr_server.call_tool(
            "ocr_recognize",
            {"image": sample_b64, "backend": "easyocr"},
        )

    data = json.loads(response[0].text)
    assert data == [
        {"text": "hello", "bbox": [10, 20, 30, 40], "confidence": 0.95}
    ]


@pytest.mark.asyncio
async def test_ocr_recognize_handler_error_returns_error_json(sample_b64):
    fake_engine = type(
        "E",
        (),
        {"recognize": lambda self, image: (_ for _ in ()).throw(RuntimeError("boom"))},
    )()

    with patch.object(ocr_engine, "_get_engine", return_value=fake_engine):
        response = await ocr_server.call_tool(
            "ocr_recognize",
            {"image": sample_b64, "backend": "easyocr"},
        )

    data = json.loads(response[0].text)
    assert "error" in data
    assert "boom" in data["error"]


@pytest.mark.asyncio
async def test_ocr_result_to_dict_roundtrip():
    result = OCRResult(text="hi", bbox=(1, 2, 3, 4), confidence=0.8)
    obj = ocr_server._ocr_result_to_dict(result)
    assert obj == {"text": "hi", "bbox": [1, 2, 3, 4], "confidence": 0.8}


@pytest.mark.asyncio
async def test_decode_image(sample_b64):
    image = ocr_server._decode_image(sample_b64)
    assert image.size == (32, 32)
    assert image.mode == "RGB"


@pytest.mark.asyncio
async def test_ocr_list_backends_subprocess(ocr_server_cmd):
    client = McpClient("perception_ocr")
    await client.connect(ocr_server_cmd)
    try:
        result = await client.call_tool("ocr_list_backends", {})
        data = json.loads(result["content"][0]["text"])
        assert data == ["paddleocr", "easyocr", "tesseract"]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_ocr_health_subprocess(ocr_server_cmd):
    client = McpClient("perception_ocr")
    await client.connect(ocr_server_cmd)
    try:
        result = await client.call_tool("ocr_health", {})
        data = json.loads(result["content"][0]["text"])
        assert data == {"status": "ok"}
    finally:
        await client.close()
