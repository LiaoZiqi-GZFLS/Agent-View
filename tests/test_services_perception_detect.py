import base64
import io
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from agent_controller.services.perception_detect import register
from agent_controller.services.perception_detect.client import (
    DetectServiceError,
    HttpDetectClient,
    McpDetectClient,
    create_client,
)
from agent_controller.services.perception_detect.engine import (
    detect,
    health,
    list_backends,
)
from agent_controller.services.perception_detect.schema import (
    DetectBackendsResponse,
    DetectRequest,
    DetectResponse,
    DetectedElement,
    HealthResponse,
)


def _b64_white_png():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _white_image():
    return Image.new("RGB", (32, 32), "white")


def test_request_defaults():
    req = DetectRequest(image=_b64_white_png())
    assert req.backend == "omniparser"
    assert req.device == "auto"
    assert req.enable_caption is False
    assert req.weights_dir == "weights"


def test_response_roundtrip():
    resp = DetectResponse(
        elements=[
            DetectedElement(type="button", bbox=(1, 2, 3, 4), confidence=0.9, text="OK")
        ]
    )
    data = resp.model_dump()
    assert data["elements"][0]["type"] == "button"
    assert data["elements"][0]["bbox"] == (1, 2, 3, 4)


def test_backends_response():
    resp = DetectBackendsResponse(backends=["omniparser", "opencv"])
    assert resp.model_dump()["backends"] == ["omniparser", "opencv"]


def test_health_response():
    resp = HealthResponse()
    assert resp.model_dump()["status"] == "ok"


def test_list_backends():
    resp = list_backends()
    assert resp.backends == ["omniparser", "opencv"]


def test_health():
    resp = health()
    assert resp["status"] == "ok"


def test_detect_uses_mock_backend():
    fake_element = SimpleNamespace(
        type="button", bbox=(1, 2, 3, 4), confidence=0.95, text="Submit"
    )
    fake_backend = SimpleNamespace(detect=lambda image: [fake_element])
    with patch(
        "agent_controller.services.perception_detect.engine._get_backend",
        return_value=fake_backend,
    ):
        resp = detect(DetectRequest(image=_b64_white_png()))
    assert len(resp.elements) == 1
    assert resp.elements[0].type == "button"
    assert resp.elements[0].bbox == (1, 2, 3, 4)
    assert resp.elements[0].confidence == pytest.approx(0.95)
    assert resp.elements[0].text == "Submit"


def test_detect_decodes_image():
    captured = {}

    class FakeBackend:
        def detect(self, image):
            captured["size"] = image.size
            captured["mode"] = image.mode
            return []

    with patch(
        "agent_controller.services.perception_detect.engine._get_backend",
        return_value=FakeBackend(),
    ):
        detect(DetectRequest(image=_b64_white_png()))
    assert captured["size"] == (32, 32)
    assert captured["mode"] == "RGB"


def test_create_client_mcp_requires_mcp_client():
    with pytest.raises(DetectServiceError):
        create_client("mcp")


def test_create_client_unknown_mode():
    with pytest.raises(DetectServiceError):
        create_client("unknown")


def test_mcp_client_parses_response():
    mcp = MagicMock()
    mcp.call_tool_sync.return_value = {
        "content": [
            {
                "type": "text",
                "text": '[{"type": "button", "bbox": [1, 2, 3, 4], "confidence": 0.9, "text": "hi"}]',
            }
        ]
    }
    client = McpDetectClient(mcp)
    resp = client.detect(_white_image())
    assert resp.elements[0].type == "button"
    assert resp.elements[0].bbox == (1, 2, 3, 4)
    assert resp.elements[0].text == "hi"
    assert mcp.call_tool_sync.call_args[0][0] == "detect_icons"


def test_mcp_client_empty_response_raises():
    mcp = MagicMock()
    mcp.call_tool_sync.return_value = {"content": []}
    client = McpDetectClient(mcp)
    with pytest.raises(DetectServiceError):
        client.detect(_white_image())


def test_http_client_parses_response():
    fake_response = MagicMock()
    fake_response.raise_for_status = MagicMock()
    fake_response.json.return_value = [
        {"type": "input", "bbox": [5, 6, 7, 8], "confidence": 0.8, "text": ""}
    ]
    with patch(
        "agent_controller.services.perception_detect.client.httpx.post",
        return_value=fake_response,
    ):
        client = HttpDetectClient("http://localhost:8002")
        resp = client.detect(_white_image())
    assert resp.elements[0].type == "input"
    assert resp.elements[0].bbox == (5, 6, 7, 8)


def test_mcp_client_surfaces_error():
    mcp = MagicMock()
    mcp.call_tool_sync.return_value = {
        "content": [
            {
                "type": "text",
                "text": '{"error": "backend failed"}',
            }
        ]
    }
    client = McpDetectClient(mcp)
    with pytest.raises(DetectServiceError, match="backend failed"):
        client.detect(_white_image())


def test_http_client_surfaces_error():
    fake_response = MagicMock()
    fake_response.raise_for_status = MagicMock()
    fake_response.json.return_value = {"error": "inference failed"}
    with patch(
        "agent_controller.services.perception_detect.client.httpx.post",
        return_value=fake_response,
    ):
        client = HttpDetectClient("http://localhost:8002")
        with pytest.raises(DetectServiceError, match="inference failed"):
            client.detect(_white_image())


def test_mcp_health_check_ok():
    from agent_controller.services.perception_detect import _perception_detect_health_check

    mock_client = MagicMock()
    mock_client.call_tool_sync.return_value = {
        "content": [{"type": "text", "text": '{"status": "ok"}'}]
    }
    mock_manager = MagicMock()
    mock_manager.get_client.return_value = mock_client
    registry = MagicMock()
    registry._get_mcp_manager.return_value = mock_manager

    fake_settings = MagicMock()
    fake_settings.services_perception_detect_mode = "mcp"
    with patch("agent_controller.config.settings", fake_settings):
        ok, msg = _perception_detect_health_check(registry, "perception_detect")
    assert ok is True
    assert msg == "healthy"


def test_http_health_check_ok():
    from agent_controller.services.perception_detect import _perception_detect_health_check

    fake_response = MagicMock()
    fake_response.status_code = 200
    fake_response.raise_for_status = MagicMock()
    registry = MagicMock()

    fake_settings = MagicMock()
    fake_settings.services_perception_detect_mode = "http"
    fake_settings.services_perception_detect_url = "http://localhost:8002"
    fake_settings.services_perception_detect_timeout = 5.0
    with patch("agent_controller.config.settings", fake_settings), patch(
        "httpx.get",
        return_value=fake_response,
    ):
        ok, msg = _perception_detect_health_check(registry, "perception_detect")
    assert ok is True
    assert "HTTP 200" in msg


def test_register_adds_service():
    # Ensure the factory is idempotent.
    register()
    from agent_controller.services.registry import ServiceRegistry
    assert "perception_detect" in ServiceRegistry.registered_services()
