from typing import List

import cv2
import numpy as np
from PIL import Image

from agent_controller.perception.detector import BaseDetector, UIElement


class OpenCVDetector(BaseDetector):
    """Heuristic detector that finds clickable rectangular regions.

    Uses Canny edges + external contours to propose bounding boxes. Pure
    OpenCV, no model download. Lower precision than a trained detector but a
    zero-dependency default for getting a real screen into the SDK.
    """

    def __init__(
        self,
        min_width: int = 24,
        min_height: int = 16,
        max_area_ratio: float = 0.9,
        classify: bool = False,
    ):
        self.min_width = min_width
        self.min_height = min_height
        self.max_area_ratio = max_area_ratio
        self.classify = classify

    def _classify_shape(self, w: int, h: int) -> str:
        """Map a rectangle to a UI type using conservative geometry rules.

        Only promotes boxes with strong, unambiguous shapes; everything else
        stays ``element`` so a low-confidence guess never misleads the agent.
        ``input`` requires a longer aspect than ``button`` so the two wide
        cases stay disjoint (a 2:1 box is a button, a 5:1 box is an input).
        """
        if h <= 0:
            return "element"
        aspect = w / h

        # Button: short, wide-ish rectangle (typical push button).
        if 1.2 <= aspect <= 6.0 and 20 <= h <= 80:
            return "button"

        # Input: long, thin horizontal bar (text field / search box).
        if aspect >= 3.0 and 15 <= h <= 50:
            return "input"

        # Icon: roughly square and small.
        if 0.7 <= aspect <= 1.4 and w <= 80 and h <= 80:
            return "icon"

        return "element"

    def detect(self, image: Image.Image) -> List[UIElement]:
        rgb = np.asarray(image.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        # Dilate so adjacent edges close into regions for external contours.
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        img_area = rgb.shape[0] * rgb.shape[1]
        elements: List[UIElement] = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w < self.min_width or h < self.min_height:
                continue
            if (w * h) > img_area * self.max_area_ratio:
                continue  # Skip boxes that cover nearly the whole screen.
            elem_type = self._classify_shape(w, h) if self.classify else "element"
            elements.append(
                UIElement(
                    type=elem_type,
                    bbox=(int(x), int(y), int(w), int(h)),
                    confidence=0.55 if elem_type != "element" else 0.5,
                    text="",
                )
            )
        return elements
