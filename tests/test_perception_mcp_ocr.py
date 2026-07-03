"""Tests for the MCP-backed OCR client wrappers."""
import base64
import io
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from agent_controller.perception.mcp_client import (
    McpBackendError,
    decode_ocr_result,
    decode_uielement,
    encode_image,
    get_mcp_client,
    parse_json_response,
)
from agent_controller.perception.ocr import (
    BaseOCREngine,
    McpOCREngine,
    ServicesOcrEngine,
    _resolve_auto_backend,
    get_ocr_engine,
)
from agent_controller.services.perception_ocr.schema import (
    OcrRecognizeResponse,
    OcrResultItem,
)


@pytest.fixture
def sample_image():
    return Image.new("RGB", (64, 32), "white")


def test_encode_image_roundtrips(sample_image):
    b64 = encode_image(sample_image)
    raw = base64.b64decode(b64)
    decoded = Image.open(io.BytesIO(raw))
    assert decoded.size == (64, 32)


def test_decode_ocr_result():
    obj = {"text": "hello", "bbox": [1, 2, 3, 4], "confidence": 0.9}
    result = decode_ocr_result(obj)
    assert result.text == "hello"
    assert result.bbox == (1, 2, 3, 4)
    assert result.confidence == pytest.approx(0.9)


def test_decode_uielement():
    obj = {
        "type": "button",
        "bbox": [10, 20, 30, 40],
        "confidence": 0.85,
        "text": "OK",
        "state": "enabled",
        "parent_id": "container_1",
        "meta": {"click_point": [25, 30]},
    }
    el = decode_uielement(obj)
    assert el.type == "button"
    assert el.bbox == (10, 20, 30, 40)
    assert el.text == "OK"
    assert el.meta == {"click_point": [25, 30]}


def test_parse_json_response_parses_text_content():
    result = {"content": [{"type": "text", "text": '[{"text": "hi"}]'}]}
    assert parse_json_response(result) == [{"text": "hi"}]


def test_parse_json_response_empty_raises():
    with pytest.raises(McpBackendError):
        parse_json_response({"content": []})


def test_parse_json_response_invalid_json_raises():
    with pytest.raises(McpBackendError):
        parse_json_response({"content": [{"type": "text", "text": "not-json"}]})


def test_get_mcp_client_returns_client_when_manager_has_one():
    fake_client = MagicMock()
    fake_manager = MagicMock()
    fake_manager.get_client.return_value = fake_client
    with patch(
        "agent_controller.mcp.get_mcp_manager",
        return_value=fake_manager,
    ):
        assert get_mcp_client("perception_ocr") is fake_client


def test_get_mcp_client_returns_none_when_import_fails():
    with patch(
        "agent_controller.mcp.get_mcp_manager",
        side_effect=ImportError("no mcp"),
    ):
        assert get_mcp_client("perception_ocr") is None


def test_mcp_ocr_engine_recognize_success(sample_image):
    fake_client = MagicMock()
    fake_client.call_tool_sync.return_value = {
        "content": [
            {
                "type": "text",
                "text": '[{"text": "hello", "bbox": [1, 2, 3, 4], "confidence": 0.95}]',
            }
        ]
    }
    with patch(
        "agent_controller.perception.mcp_client.get_mcp_client",
        return_value=fake_client,
    ):
        engine = McpOCREngine(backend="easyocr")
        results = engine.recognize(sample_image)

    assert len(results) == 1
    assert results[0].text == "hello"
    assert results[0].bbox == (1, 2, 3, 4)
    call_args = fake_client.call_tool_sync.call_args
    assert call_args[0][0] == "ocr_recognize"
    assert call_args[0][1]["backend"] == "easyocr"
    assert call_args[0][1]["lang"] == "chi_sim+eng"


def test_mcp_ocr_engine_server_unavailable(sample_image):
    with patch("agent_controller.perception.mcp_client.get_mcp_client", return_value=None):
        engine = McpOCREngine()
        with pytest.raises(McpBackendError):
            engine.recognize(sample_image)


def test_mcp_ocr_engine_error_response(sample_image):
    fake_client = MagicMock()
    fake_client.call_tool_sync.return_value = {
        "content": [{"type": "text", "text": '{"error": "model failed"}'}]
    }
    with patch(
        "agent_controller.perception.mcp_client.get_mcp_client",
        return_value=fake_client,
    ):
        engine = McpOCREngine()
        with pytest.raises(McpBackendError, match="model failed"):
            engine.recognize(sample_image)


def test_get_ocr_engine_explicit_mcp_backend():
    # Ensure a fresh cache for this backend.
    from agent_controller.perception.ocr import _ENGINE_CACHE

    _ENGINE_CACHE.pop("mcp", None)
    engine = get_ocr_engine("mcp")
    assert isinstance(engine, McpOCREngine)


def test_resolve_auto_backend_prefers_mcp_when_enabled(monkeypatch):
    from agent_controller.config import settings
    from agent_controller.perception.ocr import _ENGINE_CACHE

    _ENGINE_CACHE.clear()
    monkeypatch.setattr(settings, "mcp_perception_ocr_enabled", True)
    monkeypatch.setattr(settings, "ocr_backend", "auto")

    fake_client = MagicMock()
    fake_client.call_tool_sync.return_value = {
        "content": [{"type": "text", "text": "[]"}]
    }
    with patch(
        "agent_controller.perception.mcp_client.get_mcp_client",
        return_value=fake_client,
    ):
        engine, probed = _resolve_auto_backend()

    assert isinstance(engine, McpOCREngine)
    assert probed is True


def test_resolve_auto_backend_skips_mcp_when_disabled(monkeypatch):
    from agent_controller.config import settings
    from agent_controller.perception.ocr import _ENGINE_CACHE

    _ENGINE_CACHE.clear()
    monkeypatch.setattr(settings, "mcp_perception_ocr_enabled", False)
    monkeypatch.setattr(settings, "ocr_backend", "auto")

    # If MCP is disabled, McpOCREngine should never be constructed.
    with patch.object(McpOCREngine, "__init__", side_effect=AssertionError("MCP disabled")):
        # The local backends will likely fail in a test environment; we only care
        # that the MCP candidate is not chosen. Patch the rest of the chain so the
        # function terminates quickly with a fallback.
        with patch(
            "agent_controller.perception.ocr.EasyOCREngine",
            return_value=BaseOCREngine(),
        ) as mock_easy:
            mock_easy.return_value.recognize = lambda image: []
            engine, probed = _resolve_auto_backend()

    assert not isinstance(engine, McpOCREngine)


def test_services_ocr_engine_recognize_success(sample_image):
    fake_service_client = MagicMock()
    fake_service_client.recognize.return_value = OcrRecognizeResponse(
        results=[OcrResultItem(text="hello", bbox=(1, 2, 3, 4), confidence=0.95)]
    )
    fake_registry = MagicMock()
    fake_registry.get_client.return_value = fake_service_client

    with patch(
        "agent_controller.services.registry.ServiceRegistry",
        return_value=fake_registry,
    ):
        engine = ServicesOcrEngine(backend="easyocr")
        results = engine.recognize(sample_image)

    assert len(results) == 1
    assert results[0].text == "hello"
    assert results[0].bbox == (1, 2, 3, 4)
    call_args = fake_service_client.recognize.call_args
    assert call_args.kwargs["backend"] == "easyocr"
    assert call_args.kwargs["lang"] == "chi_sim+eng"


def test_services_ocr_engine_forwards_service_unavailable(sample_image):
    from agent_controller.services.registry import ServiceUnavailableError

    fake_registry = MagicMock()
    fake_registry.get_client.side_effect = ServiceUnavailableError("not running")

    with patch(
        "agent_controller.services.registry.ServiceRegistry",
        return_value=fake_registry,
    ):
        engine = ServicesOcrEngine()
        with pytest.raises(ServiceUnavailableError, match="not running"):
            engine.recognize(sample_image)


def test_resolve_auto_backend_prefers_services_when_enabled(monkeypatch):
    from agent_controller.config import settings
    from agent_controller.perception.ocr import _ENGINE_CACHE

    _ENGINE_CACHE.clear()
    monkeypatch.setattr(settings, "services_perception_ocr_enabled", True)
    monkeypatch.setattr(settings, "mcp_perception_ocr_enabled", False)
    monkeypatch.setattr(settings, "ocr_backend", "auto")

    fake_service_client = MagicMock()
    fake_service_client.recognize.return_value = OcrRecognizeResponse(results=[])
    fake_registry = MagicMock()
    fake_registry.get_client.return_value = fake_service_client

    with patch(
        "agent_controller.services.registry.ServiceRegistry",
        return_value=fake_registry,
    ):
        engine, probed = _resolve_auto_backend()

    assert isinstance(engine, ServicesOcrEngine)
    assert probed is True
