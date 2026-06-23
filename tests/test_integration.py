from agent_controller import perception
from agent_controller.perception import get_screen_representation, perceive_screen
from agent_controller.perception.detector import UIElement
from agent_controller.representation.formatter import ScreenRepresentation


class _EmptyOCR:
    def recognize(self, image):
        return []


def _patch_perception(monkeypatch, ocr=None, detector_elements=None):
    """Isolate the pipeline from real OCR/detector/window/screenshot."""
    monkeypatch.setattr(perception, "get_ocr_engine", lambda *a, **k: ocr or _EmptyOCR())
    # Disable UIA augmentation: otherwise the real foreground window's native
    # controls (scrollbar / min-max-close) get injected into this otherwise
    # mocked pipeline, making element counts non-deterministic.
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)

    class _Detector:
        def detect(self, image):
            return list(detector_elements or [])

    monkeypatch.setattr(perception, "get_detector", lambda *a, **k: _Detector())
    monkeypatch.setattr(
        perception,
        "get_active_window",
        lambda: perception.WindowInfo(
            title="Test", rect=(0, 0, 800, 600), is_active=True
        ),
    )


def test_perceive_screen_returns_markup(monkeypatch):
    els = [UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK")]
    _patch_perception(monkeypatch, detector_elements=els)
    markup = perceive_screen()
    assert isinstance(markup, str)
    assert "btn_" in markup
    assert markup.startswith("# window")


def test_get_screen_representation_dedups(monkeypatch):
    class _OCR:
        def recognize(self, image):
            return [
                type(
                    "R",
                    (),
                    {"text": "OK", "bbox": (12, 11, 48, 19), "confidence": 0.95},
                )()
            ]

    els = [UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="")]
    _patch_perception(monkeypatch, ocr=_OCR(), detector_elements=els)
    rep = get_screen_representation()
    assert isinstance(rep, ScreenRepresentation)
    texts = [m.element.text for m in rep.marked]
    assert "OK" in texts
    assert len(rep.marked) == 1


def test_capture_is_retried(monkeypatch):
    els = [UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK")]
    _patch_perception(monkeypatch, detector_elements=els)

    calls = {"n": 0}

    class _FlakyCapture:
        def capture(self):
            calls["n"] += 1
            if calls["n"] < 2:
                raise RuntimeError("transient grab failure")
            from PIL import Image

            return Image.new("RGB", (800, 600), color="white")

    monkeypatch.setattr(perception, "ScreenshotCapture", lambda *a, **k: _FlakyCapture())
    rep = get_screen_representation()
    assert calls["n"] == 2
    assert len(rep.marked) == 1
