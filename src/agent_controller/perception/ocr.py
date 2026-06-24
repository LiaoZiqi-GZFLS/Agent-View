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


def _to_list(value):
    """Coerce a numpy array (or array-like) to a plain Python list; pass through."""
    if value is None:
        return None
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    return value


def _parse_paddle_results(raw) -> List[OCRResult]:
    """Parse PaddleOCR output into OCRResults, tolerant of 3.x and 2.x shapes.

    PaddleOCR 3.x ``.predict()`` / ``.ocr()`` returns a list of dict-like result
    objects with parallel ``rec_texts`` / ``rec_scores`` / ``rec_polys`` (or
    ``dt_polys``) lists. PaddleOCR 2.x ``.ocr()`` returned one nested list per
    image of ``[box, (text, score)]`` lines. Best-effort: missing/empty entries
    are skipped and nothing raises.
    """
    results: List[OCRResult] = []
    if not raw:
        return results

    for item in raw:
        if item is None:
            continue

        # 3.x: dict-like result object with parallel arrays.
        get = getattr(item, "get", None)
        if callable(get) and (get("rec_texts") is not None or get("dt_polys") is not None):
            texts = _to_list(item.get("rec_texts")) or []
            scores = _to_list(item.get("rec_scores"))
            polys = _to_list(item.get("rec_polys"))
            if polys is None:
                polys = _to_list(item.get("dt_polys")) or []
            n = min(len(texts), len(polys))
            for i in range(n):
                poly = _to_list(polys[i])
                x, y, w, h = _bbox_from_polygon(poly)
                score = float(scores[i]) if scores is not None and i < len(scores) else 1.0
                results.append(
                    OCRResult(text=str(texts[i]), bbox=(x, y, w, h), confidence=score)
                )
            continue

        # 2.x: a list of [box, (text, score)] lines for one image.
        if isinstance(item, (list, tuple)):
            for line in item:
                if line is None:
                    continue
                box, (text, score) = line
                x, y, w, h = _bbox_from_polygon(box)
                results.append(
                    OCRResult(text=str(text), bbox=(x, y, w, h), confidence=float(score))
                )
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
            try:
                # PaddleOCR 3.x: angle classification is now
                # ``use_textline_orientation``; the doc-scan preprocessing steps
                # are irrelevant for screenshots, so disable them to skip extra
                # model downloads and reduce latency. ``enable_mkldnn=False`` is
                # required on Windows — the 3.x PaddleX/PIR executor otherwise
                # hits an unimplemented onednn attribute conversion (the legacy
                # ``FLAGS_use_mkldnn`` env flag is ignored by this path).
                self._ocr = PaddleOCR(
                    lang="ch",
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False,
                    enable_mkldnn=False,
                )
            except TypeError:
                # PaddleOCR 2.x signature.
                self._ocr = PaddleOCR(use_angle_cls=True, lang="ch")

    def recognize(self, image: Image.Image) -> List[OCRResult]:
        self._lazy_init()
        arr = np.array(image)
        # PaddleOCR expects OpenCV (BGR) channel order; PIL gives us RGB.
        if arr.ndim == 3 and arr.shape[2] == 3:
            arr = np.ascontiguousarray(arr[:, :, ::-1])
        predict = getattr(self._ocr, "predict", None)
        if callable(predict):
            raw_results = predict(arr)
        else:
            raw_results = self._ocr.ocr(arr)
        return _parse_paddle_results(raw_results)


def get_ocr_engine(backend: str | None = None) -> BaseOCREngine:
    """Return an OCR engine instance based on the given backend or settings.

    Defaults to PaddleOCR; EasyOCR is the explicit opt-in.
    """
    from agent_controller.config import settings
    backend = backend or settings.ocr_backend
    if backend == "easyocr":
        return EasyOCREngine()
    return PaddleOCREngine()
