"""Tests for routing the main-process detector through the perception_detect service."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

import agent_controller.config as config
from agent_controller.perception.detector import (
    MockDetector,
    ServiceDetector,
    UIElement,
    _DETECTOR_CACHE,
    get_detector,
)
from agent_controller.services.perception_detect.client import DetectServiceError
from agent_controller.services.registry import ServiceRegistry, ServiceUnavailableError


def _white_image():
    return Image.new("RGB", (64, 64), "white")


def _fake_detect_client(elements):
    client = MagicMock()
    client.detect.return_value = SimpleNamespace(elements=elements)
    return client


@pytest.fixture
def clear_detector_cache():
    _DETECTOR_CACHE.clear()
    yield
    _DETECTOR_CACHE.clear()


def test_get_detector_returns_service_detector_when_services_enabled(
    monkeypatch, clear_detector_cache
):
    monkeypatch.setattr(config.settings, "services_perception_detect_enabled", True)
    monkeypatch.setattr(config.settings, "mcp_perception_detect_enabled", False)

    fake_client = _fake_detect_client(
        [
            SimpleNamespace(
                type="button",
                bbox=(10, 20, 30, 40),
                confidence=0.9,
                text="OK",
                state="",
                parent_id="container_1",
                meta={"click_point": (25, 40)},
            )
        ]
    )

    def fake_get_client(self, name):
        if name == "perception_detect":
            return fake_client
        raise RuntimeError(f"unexpected service {name}")

    monkeypatch.setattr(ServiceRegistry, "get_client", fake_get_client)

    detector = get_detector("mock")
    assert isinstance(detector, ServiceDetector)

    elements = detector.detect(_white_image())
    assert len(elements) == 1
    elem = elements[0]
    assert isinstance(elem, UIElement)
    assert elem.type == "button"
    assert elem.bbox == (10, 20, 30, 40)
    assert elem.confidence == pytest.approx(0.9)
    assert elem.text == "OK"
    assert elem.parent_id == "container_1"
    assert elem.meta == {"click_point": (25, 40)}


def test_get_detector_returns_service_detector_when_legacy_mcp_enabled(
    monkeypatch, clear_detector_cache
):
    monkeypatch.setattr(config.settings, "services_perception_detect_enabled", False)
    monkeypatch.setattr(config.settings, "mcp_perception_detect_enabled", True)

    fake_client = _fake_detect_client(
        [
            SimpleNamespace(
                type="input",
                bbox=(5, 5, 20, 20),
                confidence=0.85,
                text="",
                state="",
                parent_id=None,
                meta={},
            )
        ]
    )

    monkeypatch.setattr(
        ServiceRegistry,
        "get_client",
        lambda self, name: fake_client if name == "perception_detect" else None,
    )

    detector = get_detector("mock")
    assert isinstance(detector, ServiceDetector)
    assert detector.detect(_white_image())[0].type == "input"


def test_service_detector_falls_back_to_local_on_service_unavailable(
    monkeypatch, clear_detector_cache
):
    monkeypatch.setattr(config.settings, "services_perception_detect_enabled", True)

    def fake_get_client(self, name):
        raise ServiceUnavailableError("not running")

    monkeypatch.setattr(ServiceRegistry, "get_client", fake_get_client)

    detector = get_detector("mock")
    assert isinstance(detector, ServiceDetector)

    elements = detector.detect(_white_image())
    # Local MockDetector returns two elements.
    assert len(elements) == 2
    assert elements[0].type == "button"


def test_service_detector_falls_back_to_local_on_detect_service_error(
    monkeypatch, clear_detector_cache
):
    monkeypatch.setattr(config.settings, "services_perception_detect_enabled", True)

    fake_client = MagicMock()
    fake_client.detect.side_effect = DetectServiceError("inference failed")

    monkeypatch.setattr(
        ServiceRegistry,
        "get_client",
        lambda self, name: fake_client,
    )

    detector = get_detector("mock")
    assert isinstance(detector, ServiceDetector)

    elements = detector.detect(_white_image())
    assert len(elements) == 2
    assert elements[0].type == "button"


def test_get_detector_default_off_returns_local_detector(
    monkeypatch, clear_detector_cache
):
    monkeypatch.setattr(config.settings, "services_perception_detect_enabled", False)
    monkeypatch.setattr(config.settings, "mcp_perception_detect_enabled", False)

    detector = get_detector("mock")
    assert isinstance(detector, MockDetector)


def test_service_detector_forwards_omniparser_settings(
    monkeypatch, clear_detector_cache
):
    monkeypatch.setattr(config.settings, "services_perception_detect_enabled", True)
    monkeypatch.setattr(config.settings, "mcp_perception_detect_enabled", False)
    monkeypatch.setattr(config.settings, "omniparser_enable_caption", True)
    monkeypatch.setattr(config.settings, "omniparser_weights_dir", "custom/weights")
    monkeypatch.setattr(config.settings, "omniparser_device", "cuda")
    monkeypatch.setattr(config.settings, "detector_opencv_classify", True)

    fake_client = _fake_detect_client([])

    def fake_get_client(self, name):
        if name == "perception_detect":
            return fake_client
        raise RuntimeError(f"unexpected service {name}")

    monkeypatch.setattr(ServiceRegistry, "get_client", fake_get_client)

    detector = get_detector("omniparser")
    assert isinstance(detector, ServiceDetector)

    detector.detect(_white_image())
    call_kwargs = fake_client.detect.call_args.kwargs
    assert call_kwargs["backend"] == "omniparser"
    assert call_kwargs["enable_caption"] is True
    assert call_kwargs["weights_dir"] == "custom/weights"
    assert call_kwargs["device"] == "cuda"
    assert call_kwargs["classify"] is True


def test_service_detector_forwards_classify_for_opencv(
    monkeypatch, clear_detector_cache
):
    monkeypatch.setattr(config.settings, "services_perception_detect_enabled", True)
    monkeypatch.setattr(config.settings, "mcp_perception_detect_enabled", False)
    monkeypatch.setattr(config.settings, "detector_opencv_classify", True)

    fake_client = _fake_detect_client([])

    monkeypatch.setattr(
        ServiceRegistry,
        "get_client",
        lambda self, name: fake_client if name == "perception_detect" else None,
    )

    detector = get_detector("opencv")
    detector.detect(_white_image())
    assert fake_client.detect.call_args.kwargs["classify"] is True
    assert fake_client.detect.call_args.kwargs["backend"] == "opencv"
