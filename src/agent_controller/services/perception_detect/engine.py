"""Pure business logic for detection; used by both MCP and HTTP servers."""
import base64
import io
from typing import Any, List

from PIL import Image

from agent_controller.services.perception_detect.client import DetectServiceError
from agent_controller.services.perception_detect.schema import (
    DetectBackendsResponse,
    DetectRequest,
    DetectResponse,
    DetectedElement,
)

_BACKEND_CACHE: dict[tuple, object] = {}


def _decode_image(image_b64: str) -> Image.Image:
    try:
        raw = base64.b64decode(image_b64)
        image = Image.open(io.BytesIO(raw))
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image
    except (ValueError, OSError) as exc:
        raise DetectServiceError(f"invalid image data: {exc}") from exc


def _get_backend(backend: str, device: str, enable_caption: bool, weights_dir: str, classify: bool):
    # Keep the import lazy so the service module loads without torch/paddle.
    from agent_controller.services.perception_detect.backends import (
        OmniParserBackend,
        OpenCVDetector,
    )

    key = (backend, device, enable_caption, weights_dir, classify)
    cached = _BACKEND_CACHE.get(key)
    if cached is not None:
        return cached

    if backend == "omniparser":
        try:
            impl = OmniParserBackend(
                weights_dir=weights_dir, enable_caption=enable_caption, device=device
            )
        except Exception as exc:
            raise DetectServiceError(f"failed to initialize {backend} backend: {exc}") from exc
    elif backend == "opencv":
        try:
            impl = OpenCVDetector(classify=classify)
        except (RuntimeError, ImportError) as exc:
            raise DetectServiceError(f"failed to initialize {backend} backend: {exc}") from exc
    else:
        raise DetectServiceError(f"unsupported backend: {backend}")

    _BACKEND_CACHE[key] = impl
    return impl


def _to_detected_element(item: Any) -> DetectedElement:
    """Convert a backend result (UIElement or Detection) to a schema element."""
    bbox = item.bbox
    text = getattr(item, "text", "") or ""
    elem_type = getattr(item, "type", None) or "icon"
    confidence = getattr(item, "confidence", 1.0)
    state = getattr(item, "state", "") or ""
    meta = getattr(item, "meta", {}) or {}
    parent_id = getattr(item, "parent_id", None)
    return DetectedElement(
        type=elem_type,
        bbox=tuple(int(v) for v in bbox),
        confidence=float(confidence),
        text=str(text),
        state=str(state),
        parent_id=parent_id,
        meta=dict(meta),
    )


def detect(req: DetectRequest) -> DetectResponse:
    image = _decode_image(req.image)
    backend = _get_backend(req.backend, req.device, req.enable_caption, req.weights_dir, req.classify)
    raw_results: List[Any] = backend.detect(image)
    elements = [_to_detected_element(r) for r in raw_results]
    return DetectResponse(elements=elements)


def list_backends() -> DetectBackendsResponse:
    return DetectBackendsResponse(backends=["omniparser", "opencv"])


def health() -> dict:
    return {"status": "ok"}
