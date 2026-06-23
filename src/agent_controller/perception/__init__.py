"""Perception module: screenshot, window info, element detection, and OCR.

Combines screenshot capture, UI element detection, and OCR into a single
deduplicated text representation the LLM can read.
"""

from agent_controller.action.retry import with_retry
from agent_controller.config import settings
from agent_controller.perception.detector import (
    BaseDetector,
    MockDetector,
    UIDetector,
    UIElement,
    get_detector,
)
from agent_controller.perception.merge import deduplicate_elements
from agent_controller.perception.ocr import (
    OCRResult,
    BaseOCREngine,
    EasyOCREngine,
    PaddleOCREngine,
    get_ocr_engine,
)
from agent_controller.perception.screenshot import ScreenshotCapture
from agent_controller.perception.window import WindowInfo, get_active_window
from agent_controller.representation.formatter import ScreenRepresentation

__all__ = [
    "OCRResult",
    "BaseOCREngine",
    "EasyOCREngine",
    "PaddleOCREngine",
    "get_ocr_engine",
    "BaseDetector",
    "MockDetector",
    "UIDetector",
    "UIElement",
    "get_detector",
    "ScreenshotCapture",
    "WindowInfo",
    "get_active_window",
    "get_screen_representation",
    "perceive_screen",
]


@with_retry(max_retries=3, backoff=0.3)
def _capture_screen():
    """Capture the screen, retrying transient grab failures."""
    return ScreenshotCapture().capture()


def get_screen_representation() -> ScreenRepresentation:
    """Capture the screen and build a deduplicated ScreenRepresentation.

    Pipeline: screenshot (with retry) -> element detection (configured backend)
    + OCR text regions -> IoU dedup -> ScreenRepresentation with active-window
    context.
    """
    image = _capture_screen()

    detector = get_detector()
    ocr = get_ocr_engine()

    visual_elements = detector.detect(image)
    text_regions = ocr.recognize(image)

    all_elements = list(visual_elements)
    for region in text_regions:
        all_elements.append(
            UIElement(
                type="text",
                bbox=region.bbox,
                confidence=region.confidence,
                text=region.text,
            )
        )

    # Augment with native UIA controls (scrollbars, window buttons, sliders)
    # that the visual path misses. Best-effort and Windows-only: a non-Windows
    # host or any error yields no extra elements and never breaks the screenshot.
    if settings.perception_uia_controls:
        try:
            from agent_controller.perception.uia_controls import (
                enumerate_window_controls,
            )

            all_elements.extend(enumerate_window_controls())
        except Exception:  # noqa: BLE001 - augmentation is best-effort
            pass

    deduped = deduplicate_elements(all_elements)

    try:
        window = get_active_window()
    except Exception:  # noqa: BLE001 - window info is best-effort context
        window = None

    return ScreenRepresentation(deduped, window=window)


def perceive_screen() -> str:
    """Return the current screen as LLM-readable text markup."""
    return get_screen_representation().to_markup()
