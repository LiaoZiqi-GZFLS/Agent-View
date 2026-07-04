import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class UIElement:
    """A detected UI element.

    Attributes:
        type: Element type, e.g. "button", "input", "element".
        bbox: Bounding box as (left, top, width, height).
        confidence: Detection confidence score in [0, 1].
        text: Optional text label or content.
        state: Optional pre-rendered, human-readable control state (e.g.
            "checked", 'value="hello"', "v=62%"). Populated by UIA augmentation
            for stateful native controls; empty for everything else. Rendered
            into the markup as a ``[state]`` segment.
        parent_id: Optional ID of the container element this element is nested
            within (e.g. a layout container). ``None`` when unknown / top-level.
        meta: Arbitrary per-element metadata bag (e.g. a precomputed
            ``click_point``). Defaults to an empty dict.
    """
    type: str
    bbox: Tuple[int, int, int, int]
    confidence: float
    text: str = ""
    state: str = ""
    parent_id: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)


class BaseDetector(ABC):
    """Interface for UI element detectors."""

    @abstractmethod
    def detect(self, image: Image.Image) -> List[UIElement]:
        ...


class MockDetector(BaseDetector):
    """Deterministic placeholder detector used for tests and smoke runs."""

    def detect(self, image: Image.Image) -> List[UIElement]:
        w, h = image.size
        return [
            UIElement(
                type="button",
                bbox=(int(w * 0.25), int(h * 0.25), int(w * 0.3), int(h * 0.15)),
                confidence=0.95,
                text="Button",
            ),
            UIElement(
                type="input",
                bbox=(int(w * 0.25), int(h * 0.55), int(w * 0.5), int(h * 0.1)),
                confidence=0.9,
                text="Input",
            ),
        ]


_DETECTOR_CACHE: dict[str, BaseDetector] = {}


def _ensure_service_registry_populated() -> None:
    """Lazily register built-in service client factories.

    Avoids import-time side effects; called just before ServiceRegistry is used.
    Idempotent because ServiceRegistry.register replaces the factory by name.
    """
    from agent_controller.services import register_builtin_services

    register_builtin_services()


def _create_local_detector(backend: str) -> BaseDetector:
    """Instantiate a local detector for ``backend`` without caching."""
    from agent_controller.config import settings

    if backend == "mock":
        return MockDetector()
    if backend == "opencv":
        from agent_controller.perception.detectors.opencv import OpenCVDetector

        return OpenCVDetector(classify=settings.detector_opencv_classify)
    if backend == "omniparser":
        from agent_controller.perception.detectors.omniparser import OmniParserDetector

        return OmniParserDetector()
    raise ValueError(f"Unknown detector backend: {backend}")


def get_detector(backend: Optional[str] = None) -> BaseDetector:
    """Return a cached detector for the given backend (defaults to settings).

    Memoized per backend at module level so a heavy backend (e.g. omniparser's
    YOLO weights) is loaded only once per process instead of being rebuilt on
    every screenshot. ``mock``/``opencv`` are cheap but cached for consistency.
    """
    from agent_controller.config import settings
    from agent_controller.services.registry import ServiceRegistry

    _ensure_service_registry_populated()

    backend = backend or settings.detector_backend
    cached = _DETECTOR_CACHE.get(backend)
    if cached is not None:
        return cached

    if ServiceRegistry.is_service_enabled("perception_detect"):
        detector: BaseDetector = ServiceDetector(backend=backend)
        _DETECTOR_CACHE[backend] = detector
        return detector

    detector = _create_local_detector(backend)
    _DETECTOR_CACHE[backend] = detector
    return detector


class UIDetector(BaseDetector):
    """Backward-compatible facade that delegates to the backend detector."""

    def __init__(self, backend: str = "mock"):
        self.backend = backend
        self._impl = get_detector(backend)

    def detect(self, image: Image.Image) -> List[UIElement]:
        return self._impl.detect(image)


class ServiceDetector(BaseDetector):
    """Detector that delegates to a perception_detect service, with local fallback."""

    def __init__(self, backend: str = "omniparser", local_detector: Optional[BaseDetector] = None):
        self.backend = backend
        self._local = local_detector
        self._client = None

    def detect(self, image: Image.Image) -> List[UIElement]:
        from agent_controller.config import settings
        from agent_controller.services.perception_detect.client import DetectServiceError
        from agent_controller.services.registry import ServiceRegistry, ServiceUnavailableError

        try:
            client = self._client or ServiceRegistry().get_client("perception_detect")
            self._client = client
            response = client.detect(
                image,
                backend=self.backend,
                device=settings.omniparser_device,
                enable_caption=settings.omniparser_enable_caption,
                weights_dir=settings.omniparser_weights_dir,
                classify=settings.detector_opencv_classify,
            )
            return [
                UIElement(
                    type=elem.type,
                    bbox=elem.bbox,
                    confidence=elem.confidence,
                    text=elem.text,
                    state=elem.state,
                    parent_id=elem.parent_id,
                    meta=elem.meta,
                )
                for elem in response.elements
            ]
        except (ServiceUnavailableError, DetectServiceError):
            logger.warning("perception_detect service unavailable; falling back to local detector", exc_info=True)
            if self._local is None:
                self._local = _create_local_detector(self.backend)
            return self._local.detect(image)
