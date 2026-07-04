import base64
import io
import json
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from agent_controller.services.vision.mcp_server import call_tool, list_tools


def _b64_white_png():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.mark.asyncio
async def test_list_tools_includes_vision_tools():
    tools = await list_tools()
    names = {t.name for t in tools}
    assert names == {"vision_complete", "vision_describe", "vision_locate", "vision_health"}


@pytest.mark.asyncio
async def test_vision_complete_returns_text():
    with patch(
        "agent_controller.services.vision.mcp_server.engine.complete"
    ) as mock_complete:
        mock_complete.return_value = MagicMock(text="hello")
        result = await call_tool("vision_complete", {"image": _b64_white_png(), "prompt": "hi"})
    assert len(result) == 1
    data = json.loads(result[0].text)
    assert data["text"] == "hello"


@pytest.mark.asyncio
async def test_vision_describe_returns_text():
    with patch(
        "agent_controller.services.vision.mcp_server.engine.describe"
    ) as mock_describe:
        mock_describe.return_value = MagicMock(text="a window")
        result = await call_tool(
            "vision_describe", {"image": _b64_white_png(), "question": "what?"}
        )
    data = json.loads(result[0].text)
    assert data["text"] == "a window"


@pytest.mark.asyncio
async def test_vision_locate_returns_coords():
    with patch(
        "agent_controller.services.vision.mcp_server.engine.locate"
    ) as mock_locate:
        mock_locate.return_value = MagicMock(found=True, x=10, y=20, note="ok")
        result = await call_tool(
            "vision_locate", {"image": _b64_white_png(), "target": "button"}
        )
    data = json.loads(result[0].text)
    assert data["found"] is True
    assert data["x"] == 10
    assert data["y"] == 20


@pytest.mark.asyncio
async def test_vision_health_returns_ok():
    with patch(
        "agent_controller.services.vision.mcp_server.engine.health"
    ) as mock_health:
        mock_health.return_value = MagicMock(model_dump=lambda: {"status": "ok"})
        result = await call_tool("vision_health", {})
    data = json.loads(result[0].text)
    assert data["status"] == "ok"


@pytest.mark.asyncio
async def test_unknown_tool_returns_error():
    result = await call_tool("vision_unknown", {})
    data = json.loads(result[0].text)
    assert "error" in data


@pytest.mark.asyncio
async def test_engine_error_returns_error_payload():
    with patch(
        "agent_controller.services.vision.mcp_server.engine.complete"
    ) as mock_complete:
        mock_complete.side_effect = RuntimeError("boom")
        result = await call_tool("vision_complete", {"image": _b64_white_png(), "prompt": "hi"})
    data = json.loads(result[0].text)
    assert "error" in data
    assert "boom" in data["error"]
