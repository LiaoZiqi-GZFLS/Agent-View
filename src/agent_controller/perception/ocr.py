from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from PIL import Image


def _bbox_from_polygon(points):
    """Convert a polygon (list of [x, y] points) to an AABB bounding box (x, y, w, h)."""
    xs = [int(p[0]) for p in points]
    ys = [int(p[1]) for p in points]
    x, y = min(xs), min(ys)
    w, h = max(xs) - x, max(ys) - y
    return x, y, w, h


@dataclass
class OCRResult:
    text: str
    bbox: Tuple[int, int, int, int]
    confidence: float = 1.0


class BaseOCREngine:
    def recognize(self, image: Image.Image) -> List[OCRResult]:
        raise NotImplementedError


class EasyOCREngine(BaseOCREngine):
    def __init__(self):
        self._reader = None

    def _lazy_init(self):
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(['ch_sim', 'en'])

    def recognize(self, image: Image.Image) -> List[OCRResult]:
        self._lazy_init()
        arr = np.array(image)
        raw_results = self._reader.readtext(arr)
        results = []
        for bbox, text, conf in raw_results:
            x, y, w, h = _bbox_from_polygon(bbox)
            results.append(OCRResult(text=text, bbox=(x, y, w, h), confidence=float(conf)))
        return results


class PaddleOCREngine(BaseOCREngine):
    def __init__(self):
        self._ocr = None

    def _lazy_init(self):
        if self._ocr is None:
            import os
            # Disable PaddlePaddle's new PIR executor and MKL-DNN to avoid
            # compatibility issues on Windows and reduce startup warnings.
            os.environ["FLAGS_enable_pir_api"] = "0"
            os.environ["FLAGS_use_mkldnn"] = "0"
            from paddleocr import PaddleOCR
            self._ocr = PaddleOCR(use_angle_cls=True, lang="ch")

    def recognize(self, image: Image.Image) -> List[OCRResult]:
        self._lazy_init()
        arr = np.array(image)
        raw_results = self._ocr.ocr(arr, cls=True)
        results = []
        if raw_results and raw_results[0]:
            for line in raw_results[0]:
                if line is None:
                    continue
                box, (text, score) = line
                x, y, w, h = _bbox_from_polygon(box)
                results.append(OCRResult(text=text, bbox=(x, y, w, h), confidence=float(score)))
        return results


def get_ocr_engine(backend: str | None = None) -> BaseOCREngine:
    """Return an OCR engine instance based on the given backend or settings."""
    from agent_controller.config import settings
    backend = backend or settings.ocr_backend
    if backend == "paddleocr":
        return PaddleOCREngine()
    return EasyOCREngine()
