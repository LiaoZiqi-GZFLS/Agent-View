from dataclasses import dataclass
from typing import List, Tuple

from PIL import Image


@dataclass
class UIElement:
    """A detected UI element.

    Attributes:
        type: Element type, e.g. "button", "input".
        bbox: Bounding box as (left, top, width, height).
        confidence: Detection confidence score in [0, 1].
        text: Optional text label or content.
    """
    type: str
    bbox: Tuple[int, int, int, int]
    confidence: float
    text: str = ""


class UIDetector:
    def __init__(self, backend: str = "mock"):
        self.backend = backend

    def detect(self, image: Image.Image) -> List[UIElement]:
        if self.backend == "mock":
            return self._mock_detect(image)
        raise NotImplementedError(f"Backend {self.backend} not implemented yet")

    def _mock_detect(self, image: Image.Image) -> List[UIElement]:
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
