"""Pure business logic for OCR; used by both MCP and HTTP servers."""
import base64
import io
from typing import Optional

from PIL import Image

from agent_controller.services.perception_ocr.backends import (
    EasyOCREngine,
    PaddleOCREngine,
    TesseractEngine,
)
from agent_controller.services.perception_ocr.schema import (
    OcrBackendsResponse,
    OcrRecognizeRequest,
    OcrRecognizeResponse,
    OcrResultItem,
)


_BACKEND_CACHE: dict[tuple, object] = {}


def _decode_image(image_b64: str) -> Image.Image:
    raw = base64.b64decode(image_b64)
    image = Image.open(io.BytesIO(raw))
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def _get_engine(backend: str, device: str, lang: str):
    # Keep the import lazy so the service module loads without torch/paddle.
    from agent_controller.services.perception_ocr.backends import (
        EasyOCREngine,
        PaddleOCREngine,
        TesseractEngine,
    )

    key = (backend, device, lang)
    cached = _BACKEND_CACHE.get(key)
    if cached is not None:
        return cached

    if backend == "paddleocr":
        force_device: Optional[str] = None if device == "auto" else device
        engine = PaddleOCREngine(force_device=force_device)
    elif backend == "easyocr":
        engine = EasyOCREngine()
    elif backend == "tesseract":
        engine = TesseractEngine(lang=lang)
    else:
        raise ValueError(f"unsupported backend: {backend}")

    _BACKEND_CACHE[key] = engine
    return engine


def recognize(req: OcrRecognizeRequest) -> OcrRecognizeResponse:
    image = _decode_image(req.image)
    engine = _get_engine(req.backend, req.device, req.lang)
    raw_results = engine.recognize(image)
    results = [
        OcrResultItem(text=r.text, bbox=r.bbox, confidence=r.confidence)
        for r in raw_results
    ]
    return OcrRecognizeResponse(results=results)


def list_backends() -> OcrBackendsResponse:
    return OcrBackendsResponse(backends=["paddleocr", "easyocr", "tesseract"])


def health() -> dict:
    return {"status": "ok"}
