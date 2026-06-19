from PIL import Image
from agent_controller.perception.detector import (
    BaseDetector,
    MockDetector,
    UIDetector,
    UIElement,
    get_detector,
)


def test_mock_detector_returns_elements():
    img = Image.new("RGB", (300, 200), color="white")
    elements = MockDetector().detect(img)
    assert len(elements) > 0
    assert isinstance(elements[0], UIElement)


def test_get_detector_returns_mock():
    assert isinstance(get_detector("mock"), MockDetector)


def test_get_detector_unknown_raises():
    import pytest

    with pytest.raises(ValueError):
        get_detector("does-not-exist")


def test_base_detector_is_abstract():
    import pytest

    with pytest.raises(TypeError):
        BaseDetector()


def test_legacy_uidetector_still_works():
    img = Image.new("RGB", (300, 200), color="white")
    elements = UIDetector(backend="mock").detect(img)
    assert len(elements) > 0
