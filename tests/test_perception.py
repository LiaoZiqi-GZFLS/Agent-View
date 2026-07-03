"""Tests for the perception module."""

import json
import os
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from agent_controller.perception.screenshot import ScreenshotCapture
from agent_controller.perception.window import WindowInfo, get_active_window, get_screen_size
from agent_controller.perception.ocr import (
    OCRResult,
    EasyOCREngine,
    OCRSubprocessError,
    PaddleOCREngine,
    TesseractEngine,
    get_ocr_engine,
    _ENGINE_CACHE,
    _resolve_auto_backend,
)
from agent_controller.perception.detector import UIDetector, UIElement
from agent_controller.perception.preprocess import scale_bbox


def test_capture_returns_pil_image():
    cap = ScreenshotCapture()
    img = cap.capture()
    assert isinstance(img, Image.Image)
    assert img.width > 0
    assert img.height > 0


def test_get_screen_size_returns_positive_tuple():
    w, h = get_screen_size()
    assert isinstance(w, int) and w > 0
    assert isinstance(h, int) and h > 0


def test_get_active_window_returns_window_info():
    info = get_active_window()
    assert isinstance(info, WindowInfo)
    assert isinstance(info.title, str)
    assert len(info.rect) == 4
    left, top, width, height = info.rect
    assert isinstance(left, int)
    assert isinstance(top, int)
    assert isinstance(width, int) and width >= 0
    assert isinstance(height, int) and height >= 0


def test_ocr_recognizes_text_in_image():
    """EasyOCREngine.recognize parses easyocr output into OCRResults.

    We inject a fake reader so this unit test does not need to import torch,
    which can fail on Windows when paddle-gpu has already added its nvidia
    DLLs to the search path (OSError [WinError 127] on cudnn_cnn64_9.dll).
    """
    img = Image.new("RGB", (200, 60), color="white")

    class FakeReader:
        def readtext(self, image):
            return [([[10, 15], [60, 15], [60, 45], [10, 45]], "Hello", 0.95)]

    engine = EasyOCREngine()
    engine._reader = FakeReader()
    results = engine.recognize(img)

    assert len(results) > 0
    assert isinstance(results[0], OCRResult)
    assert results[0].text == "Hello"
    assert results[0].bbox == (10, 15, 50, 30)
    assert results[0].confidence == 0.95


def test_tesseract_engine_parses_image_to_data():
    """TesseractEngine.recognize turns pytesseract image_to_data dicts into
    OCRResults, dropping empty text and the -1 layout-only rows, and scaling
    the 0-100 confidence to 0-1. We inject a fake pytesseract so the test needs
    neither the package nor a system tesseract binary."""
    img = Image.new("RGB", (200, 60), color="white")

    class _FakeOutput:
        DICT = "dict"

    class _FakePytesseract:
        Output = _FakeOutput

        def image_to_data(self, image, lang=None, output_type=None):
            return {
                "text": ["Hello", "", "世界"],
                "conf": ["95", "-1", "88"],
                "left": [10, 0, 70],
                "top": [15, 0, 15],
                "width": [50, 0, 40],
                "height": [30, 0, 30],
            }

    engine = TesseractEngine()
    engine._pytesseract = _FakePytesseract()
    results = engine.recognize(img)

    assert [r.text for r in results] == ["Hello", "世界"]
    assert results[0].bbox == (10, 15, 50, 30)
    assert results[0].confidence == 0.95
    assert results[1].bbox == (70, 15, 40, 30)


def test_tesseract_engine_uses_chinese_english_lang():
    """The default language pack must be chi_sim+eng."""
    img = Image.new("RGB", (10, 10), color="white")
    seen = {}

    class _FakeOutput:
        DICT = "dict"

    class _FakePytesseract:
        Output = _FakeOutput

        def image_to_data(self, image, lang=None, output_type=None):
            seen["lang"] = lang
            return {"text": [], "conf": [], "left": [], "top": [], "width": [], "height": []}

    engine = TesseractEngine()
    engine._pytesseract = _FakePytesseract()
    engine.recognize(img)

    assert seen["lang"] == "chi_sim+eng"


# --- PaddleOCR subprocess boundary helpers ---------------------------------

_FAKE_WORKER_OK = """
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("type") == "ping":
        print(json.dumps({"type": "pong"}), flush=True)
    elif req.get("type") == "ocr":
        print(json.dumps({
            "type": "ocr",
            "results": [{"text": "Subprocess", "bbox": [10, 20, 30, 40], "confidence": 0.99}]
        }), flush=True)
"""

_FAKE_WORKER_GPU_FAIL = """
import json, sys
print(json.dumps({"type": "error", "error": "simulated GPU init failure"}), flush=True)
sys.exit(1)
"""

_FAKE_WORKER_SLEEP = """
import sys, time
for line in sys.stdin:
    time.sleep(100)
"""

_FAKE_WORKER_CRASH_ONCE = """
import json, sys, os

_STATE_FILE = os.environ.get("_FAKE_WORKER_STATE_FILE")

def _read_count():
    try:
        with open(_STATE_FILE, "r") as f:
            return int(f.read().strip())
    except Exception:
        return 0

def _write_count(n):
    with open(_STATE_FILE, "w") as f:
        f.write(str(n))

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("type") == "ping":
        print(json.dumps({"type": "pong"}), flush=True)
        continue
    if req.get("type") == "ocr":
        count = _read_count()
        _write_count(count + 1)
        print(json.dumps({
            "type": "ocr",
            "results": [{"text": f"call-{count}", "bbox": [0, 0, 10, 10], "confidence": 0.9}]
        }), flush=True)
        if count == 0:
            sys.exit(1)  # crash after first response
"""


def _write_fake_worker(content: str, tmp_path) -> Path:
    script = tmp_path / "fake_paddleocr_worker.py"
    script.write_text(content, encoding="utf-8")
    return script


def _patch_worker_script(monkeypatch, script_path: Path):
    monkeypatch.setattr(
        "agent_controller.perception.ocr._PaddleWorkerClient._find_worker_script",
        lambda self: str(script_path),
    )


# --- PaddleOCR engine tests (subprocess boundary) --------------------------


def test_paddle_engine_recognize_via_subprocess(monkeypatch, tmp_path):
    """PaddleOCREngine now delegates to a subprocess worker; verify the
    response is parsed back into OCRResults."""
    script = _write_fake_worker(_FAKE_WORKER_OK, tmp_path)
    _patch_worker_script(monkeypatch, script)

    engine = PaddleOCREngine(force_device="cpu")
    img = Image.new("RGB", (100, 50), color="white")
    results = engine.recognize(img)

    assert len(results) == 1
    assert results[0].text == "Subprocess"
    assert results[0].bbox == (10, 20, 30, 40)
    assert results[0].confidence == 0.99


def test_paddle_engine_reuses_worker_process(monkeypatch, tmp_path):
    """The long-running worker process should be reused across calls."""
    script = _write_fake_worker(_FAKE_WORKER_OK, tmp_path)
    _patch_worker_script(monkeypatch, script)

    engine = PaddleOCREngine(force_device="cpu")
    img = Image.new("RGB", (32, 32), color="white")
    engine.recognize(img)
    pid1 = engine._ensure_client()._proc.pid
    engine.recognize(img)
    pid2 = engine._ensure_client()._proc.pid

    assert pid1 == pid2


def test_paddle_engine_restarts_worker_after_crash(monkeypatch, tmp_path):
    """If the worker process dies, the next call must spawn a fresh process."""
    script = _write_fake_worker(_FAKE_WORKER_CRASH_ONCE, tmp_path)
    state_file = tmp_path / "worker_state.txt"
    state_file.write_text("0", encoding="utf-8")
    monkeypatch.setenv("_FAKE_WORKER_STATE_FILE", str(state_file))
    _patch_worker_script(monkeypatch, script)

    engine = PaddleOCREngine(force_device="cpu")
    img = Image.new("RGB", (32, 32), color="white")

    results1 = engine.recognize(img)
    pid1 = engine._ensure_client()._proc.pid
    assert results1[0].text == "call-0"

    # Wait for the process to actually exit.
    engine._ensure_client()._proc.wait(timeout=5)

    results2 = engine.recognize(img)
    pid2 = engine._ensure_client()._proc.pid
    assert results2[0].text == "call-1"
    assert pid1 != pid2


def test_paddle_engine_subprocess_timeout(monkeypatch, tmp_path):
    """A hung worker must raise OCRSubprocessError, not hang forever."""
    import agent_controller.config as config

    script = _write_fake_worker(_FAKE_WORKER_SLEEP, tmp_path)
    _patch_worker_script(monkeypatch, script)
    monkeypatch.setattr(config.settings, "ocr_paddle_worker_timeout", 1)

    engine = PaddleOCREngine(force_device="cpu")
    img = Image.new("RGB", (32, 32), color="white")

    with pytest.raises(OCRSubprocessError):
        engine.recognize(img)


def test_paddle_gpu_failure_not_silent(monkeypatch, tmp_path):
    """When force_device='gpu', the worker must not silently fall back to CPU;
    initialization errors must propagate as OCRSubprocessError."""
    script = _write_fake_worker(_FAKE_WORKER_GPU_FAIL, tmp_path)
    _patch_worker_script(monkeypatch, script)

    engine = PaddleOCREngine(force_device="gpu")
    img = Image.new("RGB", (32, 32), color="white")

    with pytest.raises(OCRSubprocessError) as exc_info:
        engine.recognize(img)
    assert "simulated GPU init failure" in str(exc_info.value)


def test_deduplicate_attaches_icon_labels():
    """A text region directly below an icon becomes the icon's text label
    instead of being dropped during deduplication."""
    from agent_controller.perception.merge import deduplicate_elements
    from agent_controller.perception.detector import UIElement

    icon = UIElement(type="icon", bbox=(100, 100, 32, 32), confidence=0.9, text="")
    label = UIElement(
        type="text", bbox=(96, 138, 40, 14), confidence=0.85, text="Recycle Bin"
    )
    # An unrelated text far away should stay independent.
    other = UIElement(
        type="text", bbox=(500, 500, 60, 14), confidence=0.85, text="Far away"
    )

    result = deduplicate_elements([icon, label, other])

    # The icon should absorb the label.
    icon_result = next(e for e in result if e.type == "icon")
    assert icon_result.text == "Recycle Bin"
    # The standalone label should be dropped (not present as its own element).
    assert not any(e.type == "text" and e.text == "Recycle Bin" for e in result)
    # The far-away text remains.
    assert any(e.text == "Far away" for e in result)


def test_deduplicate_does_not_attach_misaligned_text():
    """Text that is too far horizontally or vertically from an icon should not
    be attached."""
    from agent_controller.perception.merge import deduplicate_elements
    from agent_controller.perception.detector import UIElement

    icon = UIElement(type="icon", bbox=(100, 100, 32, 32), confidence=0.9, text="")
    too_far_h = UIElement(
        type="text", bbox=(300, 138, 40, 14), confidence=0.85, text="Wrong"
    )
    too_far_v = UIElement(
        type="text", bbox=(116, 300, 40, 14), confidence=0.85, text="Below"
    )

    result = deduplicate_elements([icon, too_far_h, too_far_v])

    icon_result = next(e for e in result if e.type == "icon")
    assert icon_result.text == ""


# --- auto backend resolution -----------------------------------------------


def test_auto_backend_falls_back_to_tesseract(monkeypatch):
    # GPU paddle and EasyOCR probes fail; Tesseract probe succeeds and is chosen
    # before CPU paddle.
    def fake_probe(engine):
        return isinstance(engine, TesseractEngine)

    monkeypatch.setattr("agent_controller.perception.ocr._probe_engine", fake_probe)
    engine, probed = _resolve_auto_backend()
    assert isinstance(engine, TesseractEngine)
    assert probed is True


def test_get_ocr_engine_tesseract_backend():
    _ENGINE_CACHE.pop("tesseract", None)
    engine = get_ocr_engine("tesseract")
    assert isinstance(engine, TesseractEngine)


def test_get_ocr_engine_factory():
    # Default is now "auto"; just assert it resolves to a known engine family.
    _ENGINE_CACHE.pop("auto", None)
    engine = get_ocr_engine()
    assert isinstance(engine, (PaddleOCREngine, EasyOCREngine))

    engine_easy = get_ocr_engine("easyocr")
    assert isinstance(engine_easy, EasyOCREngine)

    engine_paddle = get_ocr_engine("paddleocr")
    assert isinstance(engine_paddle, PaddleOCREngine)


def test_get_ocr_engine_auto_caches_result():
    _ENGINE_CACHE.pop("auto", None)
    first = get_ocr_engine("auto")
    second = get_ocr_engine("auto")
    assert first is second


def test_auto_backend_prefers_gpu_paddle(monkeypatch):
    # Simulate a healthy GPU paddle and failing EasyOCR/CPU paddle probes.
    def fake_probe(engine):
        return isinstance(engine, PaddleOCREngine) and engine._force_device == "gpu"

    monkeypatch.setattr("agent_controller.perception.ocr._probe_engine", fake_probe)
    engine, probed = _resolve_auto_backend()
    assert isinstance(engine, PaddleOCREngine)
    assert engine._force_device == "gpu"
    assert probed is True


def test_auto_backend_falls_back_to_easyocr(monkeypatch):
    # GPU paddle probe fails; EasyOCR probe succeeds.
    def fake_probe(engine):
        return isinstance(engine, EasyOCREngine)

    monkeypatch.setattr("agent_controller.perception.ocr._probe_engine", fake_probe)
    engine, probed = _resolve_auto_backend()
    assert isinstance(engine, EasyOCREngine)
    assert probed is True


def test_auto_backend_all_failed_returns_unprobed_fallback(monkeypatch):
    # All probes fail: the resolver returns the unprobed fallback without claiming
    # it is healthy, so callers can avoid caching a known-bad engine.
    monkeypatch.setattr("agent_controller.perception.ocr._probe_engine", lambda _e: False)
    engine, probed = _resolve_auto_backend()
    assert isinstance(engine, EasyOCREngine)
    assert probed is False


def test_get_ocr_engine_is_cached():
    # The engine must be memoized per backend so the heavy PaddleOCR model is
    # built only once per process — re-creating it on every screenshot trips
    # the code-sandbox timeout.
    assert get_ocr_engine("paddleocr") is get_ocr_engine("paddleocr")
    assert get_ocr_engine("easyocr") is get_ocr_engine("easyocr")
    assert get_ocr_engine("paddleocr") is not get_ocr_engine("easyocr")


def test_get_detector_is_cached():
    from agent_controller.perception.detector import get_detector

    assert get_detector("mock") is get_detector("mock")


def test_parse_paddle_results_3x():
    # PaddleOCR 3.x: a list of dict-like result objects with parallel arrays.
    from agent_controller.perception.ocr import _parse_paddle_results

    raw = [
        {
            "rec_texts": ["Hello", "世界"],
            "rec_scores": [0.99, 0.88],
            "rec_polys": [
                [[10, 20], [60, 20], [60, 40], [10, 40]],
                [[70, 22], [110, 22], [110, 44], [70, 44]],
            ],
        }
    ]
    results = _parse_paddle_results(raw)
    assert len(results) == 2
    assert all(isinstance(r, OCRResult) for r in results)
    assert results[0].text == "Hello"
    assert results[0].bbox == (10, 20, 50, 20)  # (x,y,w,h) from polygon
    assert results[0].confidence == 0.99
    assert results[1].text == "世界"


def test_parse_paddle_results_3x_dt_polys_fallback():
    # When rec_polys is absent, dt_polys is used; missing scores default to 1.0.
    from agent_controller.perception.ocr import _parse_paddle_results

    raw = [
        {
            "rec_texts": ["A"],
            "dt_polys": [[[0, 0], [10, 0], [10, 10], [0, 10]]],
        }
    ]
    results = _parse_paddle_results(raw)
    assert len(results) == 1
    assert results[0].text == "A"
    assert results[0].bbox == (0, 0, 10, 10)
    assert results[0].confidence == 1.0


def test_parse_paddle_results_2x():
    # PaddleOCR 2.x: a nested list of [box, (text, score)] lines per image.
    from agent_controller.perception.ocr import _parse_paddle_results

    raw = [
        [
            [[[10, 20], [60, 20], [60, 40], [10, 40]], ("Hello", 0.97)],
            None,  # gracefully skipped
        ]
    ]
    results = _parse_paddle_results(raw)
    assert len(results) == 1
    assert results[0].text == "Hello"
    assert results[0].bbox == (10, 20, 50, 20)
    assert results[0].confidence == 0.97


def test_parse_paddle_results_empty():
    from agent_controller.perception.ocr import _parse_paddle_results

    assert _parse_paddle_results(None) == []
    assert _parse_paddle_results([]) == []


def test_mock_detector_finds_button():
    img = Image.new("RGB", (300, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 150, 100], fill="blue")

    detector = UIDetector(backend="mock")
    elements = detector.detect(img)

    assert len(elements) == 2
    assert isinstance(elements[0], UIElement)
    assert elements[0].type == "button"
    assert elements[1].type == "input"
    for el in elements:
        assert len(el.bbox) == 4
        left, top, width, height = el.bbox
        assert all(isinstance(v, int) for v in el.bbox)
        assert left >= 0 and top >= 0 and width >= 0 and height >= 0
        assert left + width <= img.width
        assert top + height <= img.height


def test_unsupported_backend_raises():
    # The detector factory rejects unknown backends at construction time.
    with pytest.raises(ValueError):
        UIDetector(backend="not_a_backend")


# --- active-window-crop OCR (pure helpers, no model) -----------------------

class _FakeWindow:
    def __init__(self, title, rect):
        self.title = title
        self.rect = rect


class _RecordingOCR:
    """OCR stub that records the size of the image it was handed and returns
    one fixed region so callers can assert which image (full vs crop) ran and
    whether bboxes were offset back to full-screen coordinates."""

    def __init__(self):
        self.seen_size = None

    def recognize(self, image):
        self.seen_size = image.size
        return [OCRResult(text="x", bbox=(5, 5, 10, 10), confidence=0.9)]


# --- OpenCV preprocessing integration -------------------------------------

class _FakeDetector:
    """Returns one element whose bbox equals the image size so we can assert
    the downscale has been undone."""

    def __init__(self, bbox):
        self.bbox = bbox

    def detect(self, image):
        return [UIElement(type="button", bbox=self.bbox, confidence=0.9, text="")]


def test_preprocessing_restores_detector_bboxes_to_physical(monkeypatch, tmp_path):
    import agent_controller.perception as perception
    from agent_controller.perception import get_screen_representation

    # 1920x1200 screen; with max_height=1080, inv = 1200/1080 = 1.111...
    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", True)
    monkeypatch.setattr(perception.settings, "perception_max_height", 1080)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)

    fake_screen = Image.new("RGB", (1920, 1200), color="white")
    # detector receives a 1728x1080 capped image and reports the full-image box
    fake_detector = _FakeDetector(bbox=(0, 0, 1728, 1080))
    monkeypatch.setattr(perception, "_capture_screen", lambda: fake_screen)
    monkeypatch.setattr(perception, "get_active_window", lambda: None)
    monkeypatch.setattr(perception, "get_detector", lambda: fake_detector)
    # No real OCR needed: disable by returning empty
    monkeypatch.setattr(perception, "get_ocr_engine", lambda: type("E", (), {"recognize": lambda self, image: []})())

    rep = get_screen_representation()

    assert len(rep.marked) == 1
    # physical box must be restored to (0,0,1920,1200)
    assert rep.marked[0].element.bbox == (0, 0, 1920, 1200)


def test_preprocessing_restores_ocr_bboxes_to_physical(monkeypatch, tmp_path):
    import agent_controller.perception as perception
    from agent_controller.perception import get_screen_representation

    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", True)
    monkeypatch.setattr(perception.settings, "perception_max_height", 1080)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)

    fake_screen = Image.new("RGB", (1920, 1200), color="white")
    fake_ocr = _RecordingOCR()  # returns (5,5,10,10) on whatever image it sees
    fake_detector = type("D", (), {"detect": lambda self, image: []})()

    monkeypatch.setattr(perception, "_capture_screen", lambda: fake_screen)
    monkeypatch.setattr(perception, "get_active_window", lambda: None)
    monkeypatch.setattr(perception, "get_detector", lambda: fake_detector)
    monkeypatch.setattr(perception, "get_ocr_engine", lambda: fake_ocr)

    rep = get_screen_representation()

    # OCR ran on the capped 1080p image; (5,5,10,10) scaled back by inv=1200/1080
    assert len(rep.marked) == 1
    inv = 1200 / 1080
    x, y, w, h = rep.marked[0].element.bbox
    assert (x, y, w, h) == (
        int(round(5 * inv)),
        int(round(5 * inv)),
        int(round(10 * inv)),
        int(round(10 * inv)),
    )


def test_preprocessing_disabled_is_identity(monkeypatch, tmp_path):
    import agent_controller.perception as perception
    from agent_controller.perception import get_screen_representation

    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)

    fake_screen = Image.new("RGB", (640, 480), color="white")
    fake_ocr = _RecordingOCR()
    fake_detector = type("D", (), {"detect": lambda self, image: []})()

    monkeypatch.setattr(perception, "_capture_screen", lambda: fake_screen)
    monkeypatch.setattr(perception, "get_active_window", lambda: None)
    monkeypatch.setattr(perception, "get_detector", lambda: fake_detector)
    monkeypatch.setattr(perception, "get_ocr_engine", lambda: fake_ocr)

    rep = get_screen_representation()

    # no downscale happened, so OCR bbox is returned verbatim
    assert len(rep.marked) == 1
    assert rep.marked[0].element.bbox == (5, 5, 10, 10)


def test_ocr_regions_crops_and_offsets_with_preprocessing(monkeypatch):
    import agent_controller.perception as perception
    from agent_controller.action.scaling import CoordinateScaler

    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", True)
    monkeypatch.setattr(perception.settings, "perception_ocr_binarize", False)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", True)
    # Pin scale to 1.0 so the crop box equals the logical rect.
    monkeypatch.setattr(
        CoordinateScaler, "detect", classmethod(lambda cls: CoordinateScaler(scale=1.0))
    )

    # Physical 2160x1440 -> work 1620x1080, inv = 4/3.
    image = Image.new("RGB", (1620, 1080), "white")
    ocr = _RecordingOCR()
    out = perception._ocr_regions(
        ocr, image, _FakeWindow("Calc", (100, 100, 400, 300)), inv=4.0 / 3.0
    )

    # Crop in work space: (75, 75) -> (375, 300) => size (300, 225).
    assert ocr.seen_size == (300, 225)
    # (5, 5, 10, 10) inside the crop is offset, then scaled back by inv.
    s = 3.0 / 4.0
    pl_work = int(round(100 * s))
    pt_work = int(round(100 * s))
    expected = scale_bbox((5 + pl_work, 5 + pt_work, 10, 10), 4.0 / 3.0)
    assert out[0].bbox == expected


def test_crop_box_physical_scales_and_clamps():
    from agent_controller.perception import _crop_box_physical

    # scale 1.5: logical (100,50,200,100) -> physical (150,75,450,225)
    assert _crop_box_physical((100, 50, 200, 100), 1.5, 1920, 1080) == (150, 75, 450, 225)
    # clamps to the image bounds
    assert _crop_box_physical((0, 0, 5000, 5000), 1.0, 800, 600) == (0, 0, 800, 600)


def test_crop_box_physical_degenerate_returns_none():
    from agent_controller.perception import _crop_box_physical

    # non-positive size
    assert _crop_box_physical((0, 0, 0, 100), 1.0, 800, 600) is None
    assert _crop_box_physical((0, 0, 100, -1), 1.0, 800, 600) is None
    # minimized window reporting -32000 lands fully off-screen -> clamps to empty
    assert _crop_box_physical((-32000, -32000, 160, 28), 1.0, 800, 600) is None


def test_ocr_regions_full_screen_when_feature_off(monkeypatch):
    import agent_controller.perception as perception

    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    ocr = _RecordingOCR()
    image = Image.new("RGB", (640, 480), "white")
    out = perception._ocr_regions(ocr, image, _FakeWindow("Calc", (10, 10, 100, 100)))

    assert ocr.seen_size == (640, 480)  # whole image OCR'd
    assert out[0].bbox == (5, 5, 10, 10)  # no offset applied


def test_ocr_regions_full_screen_when_no_window(monkeypatch):
    import agent_controller.perception as perception

    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", True)
    ocr = _RecordingOCR()
    image = Image.new("RGB", (640, 480), "white")

    # window is None -> full screen
    assert perception._ocr_regions(ocr, image, None)[0].bbox == (5, 5, 10, 10)
    assert ocr.seen_size == (640, 480)
    # window with empty title -> full screen
    perception._ocr_regions(ocr, image, _FakeWindow("", (10, 10, 100, 100)))
    assert ocr.seen_size == (640, 480)


def test_ocr_regions_crops_and_offsets(monkeypatch):
    import agent_controller.perception as perception
    from agent_controller.action.scaling import CoordinateScaler

    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", True)
    # Pin scale to 1.0 so the crop box equals the logical rect.
    monkeypatch.setattr(CoordinateScaler, "detect", classmethod(lambda cls: CoordinateScaler(scale=1.0)))

    ocr = _RecordingOCR()
    image = Image.new("RGB", (640, 480), "white")
    out = perception._ocr_regions(ocr, image, _FakeWindow("Calc", (100, 80, 200, 150)))

    assert ocr.seen_size == (200, 150)  # OCR ran on the crop, not the full screen
    # the (5,5) region inside the crop is offset back by the crop origin (100,80)
    assert out[0].bbox == (105, 85, 10, 10)


def test_resolve_device_cpu_forced(monkeypatch):
    from agent_controller.perception.ocr import PaddleOCREngine
    import agent_controller.config as config

    monkeypatch.setattr(config.settings, "ocr_device", "cpu")
    assert PaddleOCREngine()._resolve_device() == "cpu"


# --- window-scope screenshot (full-screen vs active-window) ---------------


def _pin_scaler_scale_1(monkeypatch):
    """Patch CoordinateScaler.detect() to return scale=1.0 for deterministic tests."""
    import agent_controller.perception as perception
    from agent_controller.action.scaling import CoordinateScaler

    monkeypatch.setattr(
        CoordinateScaler,
        "detect",
        classmethod(lambda cls: CoordinateScaler(scale=1.0)),
    )
    return perception


def test_window_scope_crops_capture_and_offsets_bboxes(monkeypatch):
    perception = _pin_scaler_scale_1(monkeypatch)
    from agent_controller.perception import get_screen_representation

    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)
    monkeypatch.setattr(perception.settings, "perception_qrcode_enabled", False)

    fake_screen = Image.new("RGB", (800, 600), color="white")

    class _SizedDetector:
        def __init__(self, bbox):
            self.bbox = bbox
            self.seen_size = None

        def detect(self, image):
            self.seen_size = image.size
            return [UIElement(type="button", bbox=self.bbox, confidence=0.9, text="")]

    # Window rect is logical; with scale=1.0 it becomes physical crop (100,100,500,400).
    fake_window = _FakeWindow("Calc", (100, 100, 400, 300))
    fake_detector = _SizedDetector(bbox=(10, 10, 50, 30))

    monkeypatch.setattr(perception, "_capture_screen", lambda: fake_screen)
    monkeypatch.setattr(perception, "get_active_window", lambda: fake_window)
    monkeypatch.setattr(perception, "get_detector", lambda: fake_detector)
    monkeypatch.setattr(
        perception,
        "get_ocr_engine",
        lambda: type("E", (), {"recognize": lambda self, image: []})(),
    )

    rep = get_screen_representation(scope="window")

    assert len(rep.marked) == 1
    # Detector saw the cropped 400x300 image, not the full 800x600 screen.
    assert fake_detector.seen_size == (400, 300)
    # Bbox is offset back to full-screen physical coords.
    assert rep.marked[0].element.bbox == (110, 110, 50, 30)


def test_window_scope_falls_back_to_full_screen_for_degenerate_window(monkeypatch):
    perception = _pin_scaler_scale_1(monkeypatch)
    from agent_controller.perception import get_screen_representation

    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)
    monkeypatch.setattr(perception.settings, "perception_qrcode_enabled", False)

    fake_screen = Image.new("RGB", (800, 600), color="white")

    class _FullImageDetector:
        seen_size = None

        def detect(self, image):
            _FullImageDetector.seen_size = image.size
            return [UIElement(type="button", bbox=(0, 0, image.width, image.height), confidence=0.9, text="")]

    fake_window = _FakeWindow("Minimized", (-32000, -32000, 160, 28))

    monkeypatch.setattr(perception, "_capture_screen", lambda: fake_screen)
    monkeypatch.setattr(perception, "get_active_window", lambda: fake_window)
    monkeypatch.setattr(perception, "get_detector", lambda: _FullImageDetector())
    monkeypatch.setattr(
        perception,
        "get_ocr_engine",
        lambda: type("E", (), {"recognize": lambda self, image: []})(),
    )

    rep = get_screen_representation(scope="window")

    assert len(rep.marked) == 1
    # Degenerate window -> no crop, detector saw the full screen.
    assert _FullImageDetector.seen_size == (800, 600)
    assert rep.marked[0].element.bbox == (0, 0, 800, 600)


def test_window_scope_filters_out_of_window_elements(monkeypatch):
    perception = _pin_scaler_scale_1(monkeypatch)
    from agent_controller.perception import get_screen_representation

    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)
    monkeypatch.setattr(perception.settings, "perception_qrcode_enabled", False)

    fake_screen = Image.new("RGB", (800, 600), color="white")

    class _TwoBoxDetector:
        def detect(self, image):
            return [
                # Inside the crop (100,100,500,400): offset -> (110,110,50,30).
                UIElement(type="button", bbox=(10, 10, 50, 30), confidence=0.9, text=""),
                # Outside the crop: offset -> (600,110,50,30), center x=625 > 500.
                UIElement(type="button", bbox=(500, 10, 50, 30), confidence=0.9, text=""),
            ]

    fake_window = _FakeWindow("Calc", (100, 100, 400, 300))

    monkeypatch.setattr(perception, "_capture_screen", lambda: fake_screen)
    monkeypatch.setattr(perception, "get_active_window", lambda: fake_window)
    monkeypatch.setattr(perception, "get_detector", lambda: _TwoBoxDetector())
    monkeypatch.setattr(
        perception,
        "get_ocr_engine",
        lambda: type("E", (), {"recognize": lambda self, image: []})(),
    )

    rep = get_screen_representation(scope="window")

    assert len(rep.marked) == 1
    assert rep.marked[0].element.bbox == (110, 110, 50, 30)


def test_screen_scope_is_unchanged_default(monkeypatch):
    perception = _pin_scaler_scale_1(monkeypatch)
    from agent_controller.perception import get_screen_representation

    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)
    monkeypatch.setattr(perception.settings, "perception_qrcode_enabled", False)

    fake_screen = Image.new("RGB", (800, 600), color="white")

    class _FullImageDetector:
        def detect(self, image):
            return [UIElement(type="button", bbox=(0, 0, image.width, image.height), confidence=0.9, text="")]

    monkeypatch.setattr(perception, "_capture_screen", lambda: fake_screen)
    monkeypatch.setattr(perception, "get_active_window", lambda: _FakeWindow("Calc", (100, 100, 400, 300)))
    monkeypatch.setattr(perception, "get_detector", lambda: _FullImageDetector())
    monkeypatch.setattr(
        perception,
        "get_ocr_engine",
        lambda: type("E", (), {"recognize": lambda self, image: []})(),
    )

    # Default call and explicit screen scope must both see the full image.
    rep_default = get_screen_representation()
    rep_explicit = get_screen_representation(scope="screen")

    assert rep_default.marked[0].element.bbox == (0, 0, 800, 600)
    assert rep_explicit.marked[0].element.bbox == (0, 0, 800, 600)


def test_window_scope_ocr_offsets(monkeypatch):
    perception = _pin_scaler_scale_1(monkeypatch)
    from agent_controller.perception import get_screen_representation

    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)
    monkeypatch.setattr(perception.settings, "perception_qrcode_enabled", False)

    fake_screen = Image.new("RGB", (800, 600), color="white")
    fake_ocr = _RecordingOCR()

    fake_window = _FakeWindow("Calc", (100, 100, 400, 300))

    monkeypatch.setattr(perception, "_capture_screen", lambda: fake_screen)
    monkeypatch.setattr(perception, "get_active_window", lambda: fake_window)
    monkeypatch.setattr(
        perception, "get_detector", lambda: type("D", (), {"detect": lambda self, image: []})()
    )
    monkeypatch.setattr(perception, "get_ocr_engine", lambda: fake_ocr)

    rep = get_screen_representation(scope="window")

    # OCR ran on the cropped 400x300 image.
    assert fake_ocr.seen_size == (400, 300)
    # (5,5,10,10) is offset by the crop origin (100,100).
    assert len(rep.marked) == 1
    assert rep.marked[0].element.bbox == (105, 105, 10, 10)
    assert rep.marked[0].element.type == "text"


# --- hide_self: hide agent's own window during capture --------------------


import contextlib


def test_hide_self_wraps_capture_in_hidden_context(monkeypatch):
    """hide_self=True enters the hidden-window context around capture; the flag
    is True while _capture_screen runs and False afterwards. hide_self=False
    never enters the context."""
    import agent_controller.perception as perception

    state = {"hidden": False}

    @contextlib.contextmanager
    def fake_hidden():
        state["hidden"] = True
        try:
            yield
        finally:
            state["hidden"] = False

    captures = {"flag_during": None}

    fake_screen = Image.new("RGB", (100, 100), color="white")

    def fake_capture():
        captures["flag_during"] = state["hidden"]
        return fake_screen

    monkeypatch.setattr(perception, "_hidden_agent_window", fake_hidden)
    monkeypatch.setattr(perception, "_capture_screen", fake_capture)
    monkeypatch.setattr(perception, "get_active_window", lambda: None)
    monkeypatch.setattr(perception, "get_detector", lambda: type("D", (), {"detect": lambda self, image: []})())
    monkeypatch.setattr(perception, "get_ocr_engine", lambda: type("E", (), {"recognize": lambda self, image: []})())
    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)
    monkeypatch.setattr(perception.settings, "perception_qrcode_enabled", False)

    # hide_self=True: capture runs inside the hidden context.
    perception.get_screen_representation(hide_self=True)
    assert captures["flag_during"] is True
    assert state["hidden"] is False  # restored after the block

    # hide_self=False: capture runs with the flag still False (never hidden).
    captures["flag_during"] = None
    perception.get_screen_representation(hide_self=False)
    assert captures["flag_during"] is False
    assert state["hidden"] is False


def test_perceive_screen_forwards_hide_self(monkeypatch):
    """perceive_screen forwards hide_self to get_screen_representation."""
    import agent_controller.perception as perception

    recorded = {}

    class _Rep:
        def to_markup(self):
            return ""

    def fake_get(scope="screen", hide_self=False):
        recorded["scope"] = scope
        recorded["hide_self"] = hide_self
        return _Rep()

    monkeypatch.setattr(perception, "get_screen_representation", fake_get)

    perception.perceive_screen(hide_self=True)
    assert recorded["hide_self"] is True
