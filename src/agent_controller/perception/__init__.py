"""Perception module: screenshot, window info, element detection, and OCR.

Provides high-level helpers that combine screenshot capture, UI element
detection, and OCR into a single text representation the LLM can read.
"""

from agent_controller.config import settings
from agent_controller.perception.detector import UIDetector, UIElement
from agent_controller.perception.ocr import (
    OCRResult,
    BaseOCREngine,
    EasyOCREngine,
    PaddleOCREngine,
    get_ocr_engine,
)
from agent_controller.perception.screenshot import ScreenshotCapture
from agent_controller.representation.formatter import ScreenRepresentation

__all__ = [
    "OCRResult",
    "BaseOCREngine",
    "EasyOCREngine",
    "PaddleOCREngine",
    "get_ocr_engine",
    "UIDetector",
    "UIElement",
    "ScreenshotCapture",
    "get_screen_representation",
    "perceive_screen",
]


def get_screen_representation() -> ScreenRepresentation:
    """Capture the screen and build a ScreenRepresentation.

    Combines detected UI elements (via the configured detector backend) with
    OCR text regions (via the configured OCR backend) into a single
    ScreenRepresentation whose elements carry stable IDs.
    """
    capture = ScreenshotCapture()
    image = capture.capture()

    detector = UIDetector(backend=settings.detector_backend)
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

    return ScreenRepresentation(all_elements)


def perceive_screen() -> str:
    """Return the current screen as LLM-readable text markup."""
    return get_screen_representation().to_markup()
