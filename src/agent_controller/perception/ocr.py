from dataclasses import dataclass
from typing import List, Tuple

from PIL import Image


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
        import numpy as np
        arr = np.array(image)
        raw_results = self._reader.readtext(arr)
        results = []
        for bbox, text, conf in raw_results:
            xs = [int(p[0]) for p in bbox]
            ys = [int(p[1]) for p in bbox]
            x, y, w, h = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
            results.append(OCRResult(text=text, bbox=(x, y, w, h), confidence=float(conf)))
        return results


class PaddleOCREngine(BaseOCREngine):
    def __init__(self):
        self._ocr = None

    def _lazy_init(self):
        if self._ocr is None:
            import os
            os.environ["FLAGS_enable_pir_api"] = "0"
            os.environ["FLAGS_use_mkldnn"] = "0"
            from paddleocr import PaddleOCR
            self._ocr = PaddleOCR(use_angle_cls=True, lang="ch")

    def recognize(self, image: Image.Image) -> List[OCRResult]:
        self._lazy_init()
        import numpy as np
        arr = np.array(image)
        raw_results = self._ocr.predict(arr)
        results = []
        if raw_results and raw_results[0]:
            for line in raw_results[0]:
                if line is None:
                    continue
                box, (text, score) = line
                xs = [int(p[0]) for p in box]
                ys = [int(p[1]) for p in box]
                x, y, w, h = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
                results.append(OCRResult(text=text, bbox=(x, y, w, h), confidence=float(score)))
        return results
