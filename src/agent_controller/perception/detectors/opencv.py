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
    ):
        self.min_width = min_width
        self.min_height = min_height
        self.max_area_ratio = max_area_ratio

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
            elements.append(
                UIElement(
                    type="element",
                    bbox=(int(x), int(y), int(w), int(h)),
                    confidence=0.5,
                    text="",
                )
            )
        return elements
