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


def test_opencv_detector_classify_off_by_default():
    from PIL import ImageDraw
    from agent_controller.perception.detectors.opencv import OpenCVDetector

    img = Image.new("RGB", (400, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 150, 90], outline="black", width=2)  # button-shaped

    # No classify arg => every box stays the generic "element" type.
    elements = OpenCVDetector().detect(img)
    assert len(elements) > 0
    assert all(e.type == "element" for e in elements)


def test_opencv_detector_classify_button():
    from PIL import ImageDraw
    from agent_controller.perception.detectors.opencv import OpenCVDetector

    img = Image.new("RGB", (400, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 150, 90], outline="black", width=2)  # ~100x40, aspect ~2.5

    elements = OpenCVDetector(classify=True).detect(img)
    assert any(e.type == "button" for e in elements)


def test_opencv_detector_classify_input():
    from PIL import ImageDraw
    from agent_controller.perception.detectors.opencv import OpenCVDetector

    img = Image.new("RGB", (400, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 80, 300, 110], outline="black", width=2)  # ~250x30, aspect ~8

    elements = OpenCVDetector(classify=True).detect(img)
    assert any(e.type == "input" for e in elements)


def test_opencv_detector_classify_icon():
    from PIL import ImageDraw
    from agent_controller.perception.detectors.opencv import OpenCVDetector

    img = Image.new("RGB", (200, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([60, 60, 108, 108], outline="black", width=2)  # ~48x48 square

    elements = OpenCVDetector(classify=True).detect(img)
    assert any(e.type == "icon" for e in elements)


def test_opencv_detector_classify_ambiguous_stays_element():
    from PIL import ImageDraw
    from agent_controller.perception.detectors.opencv import OpenCVDetector

    img = Image.new("RGB", (200, 300), color="white")
    draw = ImageDraw.Draw(img)
    # Tall, thin rectangle (~30x200, aspect ~0.15) matches no rule.
    draw.rectangle([60, 40, 90, 240], outline="black", width=2)

    elements = OpenCVDetector(classify=True).detect(img)
    assert elements  # the box is detected
    assert all(e.type == "element" for e in elements)


def test_opencv_detector_classify_unit_rules():
    # Direct unit coverage of the geometry rules, independent of OpenCV output.
    from agent_controller.perception.detectors.opencv import OpenCVDetector

    det = OpenCVDetector(classify=True)
    assert det._classify_shape(100, 40) == "button"   # aspect 2.5
    assert det._classify_shape(250, 30) == "input"     # aspect ~8.3
    assert det._classify_shape(48, 48) == "icon"       # square
    assert det._classify_shape(30, 200) == "element"   # tall/thin
    assert det._classify_shape(10, 0) == "element"     # guard: zero height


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

