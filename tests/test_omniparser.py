from PIL import Image
from agent_controller.perception.detector import UIElement
from agent_controller.perception.detectors.icon_detect import Detection
from agent_controller.perception.detectors.omniparser import OmniParserDetector


class _FakeDetector:
    def __init__(self, detections):
        self._d = detections

    def detect(self, image):
        return list(self._d)


class _FakeCaptioner:
    def __init__(self, captions=None, raises=False):
        self._c = captions or []
        self._raises = raises

    def caption(self, image, bboxes):
        if self._raises:
            raise RuntimeError("florence boom")
        return list(self._c)


def _img():
    return Image.new("RGB", (200, 200), color="white")


def test_detect_without_caption_returns_icons_no_text():
    det = OmniParserDetector(enable_caption=False)
    det._detector = _FakeDetector([Detection(bbox=(10, 10, 20, 20), confidence=0.8)])
    elements = det.detect(_img())
    assert len(elements) == 1
    assert elements[0].type == "icon"
    assert elements[0].bbox == (10, 10, 20, 20)
    assert elements[0].confidence == 0.8
    assert elements[0].text == ""


def test_detect_with_caption_sets_text():
    det = OmniParserDetector(enable_caption=True)
    det._detector = _FakeDetector([Detection(bbox=(10, 10, 20, 20), confidence=0.8)])
    det._captioner = _FakeCaptioner(captions=["关闭窗口"])
    elements = det.detect(_img())
    assert elements[0].text == "关闭窗口"


def test_caption_failure_degrades_to_no_text():
    det = OmniParserDetector(enable_caption=True)
    det._detector = _FakeDetector([Detection(bbox=(10, 10, 20, 20), confidence=0.8)])
    det._captioner = _FakeCaptioner(raises=True)
    elements = det.detect(_img())
    assert len(elements) == 1
    assert elements[0].text == ""


def test_no_detections_returns_empty():
    det = OmniParserDetector(enable_caption=True)
    det._detector = _FakeDetector([])
    det._captioner = _FakeCaptioner(captions=[])
    assert det.detect(_img()) == []
