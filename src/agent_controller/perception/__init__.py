"""Perception module: screenshot, window info, and OCR."""

from agent_controller.perception.ocr import (
    OCRResult,
    BaseOCREngine,
    EasyOCREngine,
    PaddleOCREngine,
    get_ocr_engine,
)

__all__ = [
    "OCRResult",
    "BaseOCREngine",
    "EasyOCREngine",
    "PaddleOCREngine",
    "get_ocr_engine",
]
