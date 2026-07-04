"""OCR engine factory and local/remote fallback chain.

The actual engine implementations live in
``agent_controller.services.perception_ocr.backends`` so they can be reused by
both the main process and the standalone ``perception_ocr`` service venv without
creating a circular dependency.
"""
import logging
from typing import List, Optional

from PIL import Image

# Register all built-in service client factories so ServicesOcrEngine can discover
# the perception_ocr client through ServiceRegistry.
from agent_controller.services import register_builtin_services

register_builtin_services()

from agent_controller.services.perception_ocr.backends import (
    BaseOCREngine,
    EasyOCREngine,
    OCRResult,
    OCRSubprocessError,
    PaddleOCREngine,
    TesseractEngine,
    _PaddleWorkerClient,
    _bbox_from_polygon,
    _parse_paddle_results,
)

logger = logging.getLogger(__name__)


class ServicesOcrEngine(BaseOCREngine):
    """OCR engine that delegates recognition to the ``perception_ocr`` service.

    The service is discovered through ``ServiceRegistry`` and may be backed by
    either a local MCP server or a remote HTTP endpoint, depending on
    ``SERVICES_PERCEPTION_OCR_*`` configuration. If the service is unavailable,
    ``recognize`` raises ``ServiceUnavailableError`` and the auto backend resolver
    falls back to a local engine.
    """

    def __init__(
        self,
        backend: str = "auto",
        device: Optional[str] = None,
        lang: str = "chi_sim+eng",
    ):
        self.backend = backend
        self.device = device
        self.lang = lang

    def recognize(self, image: Image.Image) -> List[OCRResult]:
        # Lazy import to avoid pulling the services registry into modules that only
        # use local OCR backends.
        from agent_controller.services.registry import (
            ServiceRegistry,
            ServiceUnavailableError,
        )

        client = ServiceRegistry().get_client("perception_ocr")
        server_backend = self.backend if self.backend != "auto" else "paddleocr"
        try:
            resp = client.recognize(
                image,
                backend=server_backend,
                device=self.device or "auto",
                lang=self.lang,
            )
        except ServiceUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ServiceUnavailableError(
                f"perception_ocr service call failed: {exc}"
            ) from exc
        return [
            OCRResult(text=r.text, bbox=r.bbox, confidence=r.confidence)
            for r in resp.results
        ]


class McpOCREngine(BaseOCREngine):
    """OCR engine that delegates recognition to the ``perception_ocr`` MCP server.

    This keeps the heavy OCR dependencies out of the main agent process. The MCP
    server is started by ``McpManager`` when ``mcp_perception_ocr_enabled`` is
    ``True``; if the server is unavailable, ``recognize`` raises
    ``McpBackendError`` and the auto backend resolver falls back to a local
    engine.

    .. deprecated::
        Use ``ServicesOcrEngine`` with ``SERVICES_PERCEPTION_OCR_ENABLED=true``
        instead. ``McpOCREngine`` is kept for backward compatibility with the
        legacy ``MCP_PERCEPTION_OCR_ENABLED`` flag.
    """

    def __init__(
        self,
        backend: str = "auto",
        device: Optional[str] = None,
        lang: str = "chi_sim+eng",
    ):
        self.backend = backend
        self.device = device
        self.lang = lang

    def recognize(self, image: Image.Image) -> List[OCRResult]:
        # Lazy import to avoid pulling the MCP client into modules that only use
        # local OCR backends.
        from agent_controller.perception.mcp_client import (
            McpBackendError,
            call_mcp_tool,
            decode_ocr_result,
            encode_image,
        )

        b64 = encode_image(image)
        # The MCP server does not accept "auto"; default to paddleocr there and
        # let its own device resolution pick GPU/CPU.
        server_backend = self.backend if self.backend != "auto" else "paddleocr"
        data = call_mcp_tool(
            "perception_ocr",
            "ocr_recognize",
            {
                "image": b64,
                "backend": server_backend,
                "device": self.device or "auto",
                "lang": self.lang,
            },
        )
        if not isinstance(data, list):
            raise McpBackendError(f"unexpected OCR response shape: {data!r}")
        return [decode_ocr_result(item) for item in data]


_ENGINE_CACHE: dict[str, BaseOCREngine] = {}


def _probe_engine(engine: BaseOCREngine) -> bool:
    """Force a lazy engine to initialize by running it on a tiny probe image.

    Returns True if the engine survives construction + one inference. This lets
    the auto backend pick the first healthy engine up front, so the agent loop
    never pays a cold-start timeout on a broken backend.
    """
    probe = Image.new("RGB", (32, 32), "white")
    try:
        engine.recognize(probe)
        return True
    except Exception as exc:  # noqa: BLE001 - probe is best-effort
        logger.warning("OCR engine probe failed: %s", exc)
        return False


def _resolve_auto_backend() -> tuple[BaseOCREngine, bool]:
    """Pick the first working OCR backend in priority order.

    Order: services OCR (when enabled) -> legacy MCP OCR (when enabled) -> GPU
    PaddleOCR -> CPU EasyOCR -> Tesseract -> CPU PaddleOCR. The GPU paddle probe
    uses ``force_device="gpu"`` and therefore does *not* silently fall back to
    CPU inside PaddleOCREngine; if it raises (no CUDA, OOM, WinError 127 DLL
    collision, etc.) we jump to EasyOCR, then to the lightweight Tesseract
    fallback (skipped when ``pytesseract``/the tesseract binary are absent),
    keeping the CPU paddle path last.

    Returns ``(engine, probed)``. ``probed`` is ``True`` when the returned engine
    survived construction + a probe inference; ``False`` only for the absolute
    fallback (all candidates failed), so callers can avoid memoizing a known-bad
    engine.
    """
    from agent_controller.config import settings

    candidates: list[tuple[str, ...]] = []
    if getattr(settings, "services_perception_ocr_enabled", False):
        candidates.append(("services-ocr", ServicesOcrEngine))
    if getattr(settings, "mcp_perception_ocr_enabled", False):
        candidates.append(("mcp-ocr", McpOCREngine))
    candidates.extend(
        [
            ("paddleocr-gpu", lambda: PaddleOCREngine(force_device="gpu")),
            ("easyocr-cpu", EasyOCREngine),
            ("tesseract-cpu", TesseractEngine),
            ("paddleocr-cpu", lambda: PaddleOCREngine(force_device="cpu")),
        ]
    )
    for name, factory in candidates:
        try:
            engine = factory()
            if _probe_engine(engine):
                logger.info("Auto-selected OCR backend: %s", name)
                return engine, True
        except Exception as exc:  # noqa: BLE001 - backend probe is best-effort
            logger.warning("OCR backend '%s' failed to initialize: %s", name, exc)
    logger.error(
        "All OCR backends failed; returning unprobed EasyOCREngine "
        "(will not be cached so the next call retries)"
    )
    return EasyOCREngine(), False


def get_ocr_engine(backend: str | None = None) -> BaseOCREngine:
    """Return a cached OCR engine instance based on the backend or settings.

    ``backend`` can be ``"auto"`` (default), ``"paddleocr"``, ``"easyocr"``,
    ``"tesseract"``, or ``"mcp"``. ``"auto"`` probes GPU PaddleOCR, then CPU
    EasyOCR, then Tesseract, then CPU PaddleOCR, and caches the first survivor so
    the heavy model cold start happens once. If all candidates fail, the fallback
    engine is returned but *not* cached, so the next call retries rather than
    permanently memoizing a broken engine.

    The engine is memoized per backend at module level so the heavy model is
    built only once per process — re-creating a ``PaddleOCREngine`` on every
    screenshot would rebuild the PP-OCRv6 models each call (a >30s cold start
    that trips the code-sandbox timeout). Call :func:`warmup_perception` once at
    startup to pay that cold start outside the agent loop.
    """
    from agent_controller.config import settings

    backend = backend or settings.ocr_backend
    cached = _ENGINE_CACHE.get(backend)
    if cached is not None:
        return cached
    if backend == "auto":
        engine, probed = _resolve_auto_backend()
        if probed:
            _ENGINE_CACHE[backend] = engine
        return engine
    if backend == "easyocr":
        engine: BaseOCREngine = EasyOCREngine()
    elif backend == "tesseract":
        engine = TesseractEngine()
    elif backend == "mcp":
        engine = McpOCREngine()
    else:
        engine = PaddleOCREngine()
    _ENGINE_CACHE[backend] = engine
    return engine


__all__ = [
    "BaseOCREngine",
    "EasyOCREngine",
    "McpOCREngine",
    "OCRResult",
    "OCRSubprocessError",
    "PaddleOCREngine",
    "ServicesOcrEngine",
    "TesseractEngine",
    "get_ocr_engine",
    "_PaddleWorkerClient",
    "_bbox_from_polygon",
    "_parse_paddle_results",
]
