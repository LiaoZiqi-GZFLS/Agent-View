import base64
import io
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from agent_controller.services.vision import register
from agent_controller.services.vision.client import (
    HttpVisionClient,
    McpVisionClient,
    VisionServiceError,
    create_client,
)
from agent_controller.services.vision.engine import (
    LocateResult,
    VisionModel,
    complete,
    describe,
    health,
    locate,
    normalized_to_absolute,
)
from agent_controller.services.vision.schema import (
    HealthResponse,
    VisionCompleteRequest,
    VisionDescribeRequest,
    VisionLocateRequest,
    VisionLocateResponse,
    VisionTextResponse,
)


def _b64_white_png():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _white_image():
    return Image.new("RGB", (32, 32), "white")


def test_normalized_to_absolute_full_screen():
    x, y = normalized_to_absolute(0.5, 0.25, region=(0, 0, 800, 400))
    assert (x, y) == (400, 100)


def test_normalized_to_absolute_clamps_out_of_range():
    x, y = normalized_to_absolute(1.5, -0.2, region=(0, 0, 100, 100))
    assert (x, y) == (100, 0)


def test_request_defaults():
    req = VisionCompleteRequest(image=_b64_white_png(), prompt="hi")
    assert req.prompt == "hi"

    req2 = VisionDescribeRequest(image=_b64_white_png(), question="what?")
    assert req2.question == "what?"

    req3 = VisionLocateRequest(image=_b64_white_png(), target="button")
    assert req3.region == (0, 0, 0, 0)


def test_text_response_roundtrip():
    resp = VisionTextResponse(text="hello")
    assert resp.model_dump()["text"] == "hello"


def test_locate_response_roundtrip():
    resp = VisionLocateResponse(found=True, x=10, y=20, note="ok")
    data = resp.model_dump()
    assert data["found"] is True
    assert data["x"] == 10
    assert data["y"] == 20


def test_health_response():
    resp = HealthResponse()
    assert resp.model_dump()["status"] == "ok"


def test_health():
    resp = health()
    assert resp.status == "ok"


def _fake_completion_returning(text):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = text
    return resp


def test_vision_model_complete_encodes_image():
    img = _white_image()
    vm = VisionModel(model="openai/gpt-4o", api_key="k")
    with patch("litellm.completion") as mock_c:
        mock_c.return_value = _fake_completion_returning("hello")
        out = vm.complete(img, "prompt")
    assert out == "hello"
    _, kwargs = mock_c.call_args
    content = kwargs["messages"][0]["content"]
    image_parts = [p for p in content if p.get("type") == "image_url"]
    assert image_parts and image_parts[0]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )


def test_complete_uses_settings():
    req = VisionCompleteRequest(image=_b64_white_png(), prompt="prompt")
    fake_settings = MagicMock()
    fake_settings.vision_model = "openai/gpt-4o"
    fake_settings.vision_api_key = "k"
    fake_settings.vision_base_url = ""
    with patch("agent_controller.config.settings", fake_settings), patch(
        "litellm.completion"
    ) as mock_c:
        mock_c.return_value = _fake_completion_returning("hello")
        resp = complete(req)
    assert resp.text == "hello"


def test_describe_uses_settings():
    req = VisionDescribeRequest(image=_b64_white_png(), question="q")
    fake_settings = MagicMock()
    fake_settings.vision_model = "openai/gpt-4o"
    fake_settings.vision_api_key = "k"
    fake_settings.vision_base_url = ""
    with patch("agent_controller.config.settings", fake_settings), patch(
        "litellm.completion"
    ) as mock_c:
        mock_c.return_value = _fake_completion_returning("a window")
        resp = describe(req)
    assert resp.text == "a window"
    _, kwargs = mock_c.call_args
    content = kwargs["messages"][0]["content"]
    text_parts = [p for p in content if p.get("type") == "text"]
    assert any("问题" in p.get("text", "") for p in text_parts)


def test_locate_parses_response():
    req = VisionLocateRequest(
        image=_b64_white_png(), target="button", region=(100, 200, 200, 100)
    )
    fake_settings = MagicMock()
    fake_settings.vision_model = "openai/gpt-4o"
    fake_settings.vision_api_key = "k"
    fake_settings.vision_base_url = ""
    with patch("agent_controller.config.settings", fake_settings), patch(
        "litellm.completion"
    ) as mock_c:
        mock_c.return_value = _fake_completion_returning(
            '{"found": true, "x": 0.5, "y": 0.5}'
        )
        resp = locate(req)
    assert resp.found is True
    assert (resp.x, resp.y) == (200, 250)


def test_create_client_mcp_requires_mcp_client():
    with pytest.raises(VisionServiceError):
        create_client("mcp")


def test_create_client_unknown_mode():
    with pytest.raises(VisionServiceError):
        create_client("unknown")


def test_mcp_client_complete():
    mcp = MagicMock()
    mcp.call_tool_sync.return_value = {"content": [{"type": "text", "text": '{"text": "hi"}'}]}
    client = McpVisionClient(mcp)
    assert client.complete(_white_image(), "prompt") == "hi"
    assert mcp.call_tool_sync.call_args[0][0] == "vision_complete"


def test_mcp_client_describe():
    mcp = MagicMock()
    mcp.call_tool_sync.return_value = {"content": [{"type": "text", "text": '{"text": "desc"}'}]}
    client = McpVisionClient(mcp)
    assert client.describe(_white_image(), "q") == "desc"


def test_mcp_client_locate():
    mcp = MagicMock()
    mcp.call_tool_sync.return_value = {
        "content": [{"type": "text", "text": '{"found": true, "x": 10, "y": 20, "note": "ok"}'}]
    }
    client = McpVisionClient(mcp)
    res = client.locate(_white_image(), "target")
    assert res.found is True
    assert (res.x, res.y) == (10, 20)


def test_mcp_client_empty_response_raises():
    mcp = MagicMock()
    mcp.call_tool_sync.return_value = {"content": []}
    client = McpVisionClient(mcp)
    with pytest.raises(VisionServiceError):
        client.complete(_white_image(), "prompt")


def test_mcp_client_surfaces_error():
    mcp = MagicMock()
    mcp.call_tool_sync.return_value = {
        "content": [{"type": "text", "text": '{"error": "model down"}'}]
    }
    client = McpVisionClient(mcp)
    with pytest.raises(VisionServiceError, match="model down"):
        client.complete(_white_image(), "prompt")


def test_http_client_complete():
    fake_response = MagicMock()
    fake_response.raise_for_status = MagicMock()
    fake_response.json.return_value = {"text": "hello"}
    with patch("agent_controller.services.vision.client.httpx.post", return_value=fake_response):
        client = HttpVisionClient("http://localhost:8003")
        assert client.complete(_white_image(), "prompt") == "hello"


def test_http_client_locate():
    fake_response = MagicMock()
    fake_response.raise_for_status = MagicMock()
    fake_response.json.return_value = {"found": True, "x": 5, "y": 6, "note": ""}
    with patch("agent_controller.services.vision.client.httpx.post", return_value=fake_response):
        client = HttpVisionClient("http://localhost:8003")
        res = client.locate(_white_image(), "t")
    assert (res.x, res.y) == (5, 6)


def test_http_client_surfaces_error():
    fake_response = MagicMock()
    fake_response.raise_for_status = MagicMock()
    fake_response.json.return_value = {"error": "inference failed"}
    with patch("agent_controller.services.vision.client.httpx.post", return_value=fake_response):
        client = HttpVisionClient("http://localhost:8003")
        with pytest.raises(VisionServiceError, match="inference failed"):
            client.complete(_white_image(), "prompt")


def test_mcp_health_check_ok():
    from agent_controller.services.vision import _vision_health_check

    mock_client = MagicMock()
    mock_client.call_tool_sync.return_value = {
        "content": [{"type": "text", "text": '{"status": "ok"}'}]
    }
    mock_manager = MagicMock()
    mock_manager.get_client.return_value = mock_client
    registry = MagicMock()
    registry._get_mcp_manager.return_value = mock_manager

    fake_settings = MagicMock()
    fake_settings.services_vision_mode = "mcp"
    with patch("agent_controller.config.settings", fake_settings):
        ok, msg = _vision_health_check(registry, "vision")
    assert ok is True
    assert msg == "healthy"


def test_http_health_check_ok():
    from agent_controller.services.vision import _vision_health_check

    fake_response = MagicMock()
    fake_response.status_code = 200
    fake_response.raise_for_status = MagicMock()
    registry = MagicMock()

    fake_settings = MagicMock()
    fake_settings.services_vision_mode = "http"
    fake_settings.services_vision_url = "http://localhost:8003"
    fake_settings.services_vision_timeout = 5.0
    with patch("agent_controller.config.settings", fake_settings), patch(
        "httpx.get", return_value=fake_response
    ):
        ok, msg = _vision_health_check(registry, "vision")
    assert ok is True
    assert "HTTP 200" in msg


def test_register_adds_service():
    register()
    from agent_controller.services.registry import ServiceRegistry

    assert "vision" in ServiceRegistry.registered_services()
