from dataclasses import dataclass
from typing import List, Tuple

from PIL import Image


@dataclass
class UIElement:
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
        return [
            UIElement(type="button", bbox=(50, 50, 100, 50), confidence=0.95, text="Button"),
            UIElement(type="input", bbox=(50, 120, 200, 30), confidence=0.9, text="Input"),
        ]
