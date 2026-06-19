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


def test_opencv_detector_finds_drawn_rectangle():
    from PIL import ImageDraw
    from agent_controller.perception.detectors.opencv import OpenCVDetector

    img = Image.new("RGB", (400, 300), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 200, 120], outline="black", width=3)

    elements = OpenCVDetector(min_width=20, min_height=15).detect(img)
    assert len(elements) > 0

    def overlaps(b):
        x, y, w, h = b
        return x < 200 and y < 120 and x + w > 50 and y + h > 50

    assert any(overlaps(e.bbox) for e in elements)
    assert all(e.type == "element" for e in elements)


def test_opencv_detector_filters_tiny_noise():
    from PIL import ImageDraw
    from agent_controller.perception.detectors.opencv import OpenCVDetector

    img = Image.new("RGB", (200, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 14, 14], outline="black")
    elements = OpenCVDetector(min_width=30, min_height=30).detect(img)
    assert all(e.bbox[2] >= 30 and e.bbox[3] >= 30 for e in elements)


def test_get_detector_opencv():
    from agent_controller.perception.detectors.opencv import OpenCVDetector

    assert isinstance(get_detector("opencv"), OpenCVDetector)


def test_omniparser_detector_constructs_without_model():
    from agent_controller.perception.detectors.omniparser import OmniParserDetector

    det = OmniParserDetector()
    assert det is not None


def test_omniparser_detect_raises_helpful_error_when_weights_missing(tmp_path):
    from PIL import Image
    from agent_controller.perception.detectors.omniparser import OmniParserDetector

    # Point at an empty weights dir so the underlying IconDetector cannot
    # find icon_detect/model.pt and raises an actionable RuntimeError.
    det = OmniParserDetector(weights_dir=str(tmp_path))
    img = Image.new("RGB", (100, 100), color="white")
    try:
        det.detect(img)
        assert False, "should raise"
    except RuntimeError as e:
        assert "download_omniparser_weights" in str(e)

