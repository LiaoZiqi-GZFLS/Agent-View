from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

from PIL import Image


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
    """
    type: str
    bbox: Tuple[int, int, int, int]
    confidence: float
    text: str = ""
    state: str = ""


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


def get_detector(backend: Optional[str] = None) -> BaseDetector:
    """Return a detector for the given backend (defaults to settings)."""
    from agent_controller.config import settings

    backend = backend or settings.detector_backend
    if backend == "mock":
        return MockDetector()
    if backend == "opencv":
        from agent_controller.perception.detectors.opencv import OpenCVDetector

        return OpenCVDetector()
    if backend == "omniparser":
        from agent_controller.perception.detectors.omniparser import OmniParserDetector

        return OmniParserDetector()
    raise ValueError(f"Unknown detector backend: {backend}")


class UIDetector(BaseDetector):
    """Backward-compatible facade that delegates to the backend detector."""

    def __init__(self, backend: str = "mock"):
        self.backend = backend
        self._impl = get_detector(backend)

    def detect(self, image: Image.Image) -> List[UIElement]:
        return self._impl.detect(image)
