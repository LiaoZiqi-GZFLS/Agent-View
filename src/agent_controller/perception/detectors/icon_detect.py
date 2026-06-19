import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]  # (left, top, width, height) in pixels
    confidence: float


def _yolo_xyxy_to_bbox(
    xyxy: Tuple[float, float, float, float], img_w: int, img_h: int
) -> Tuple[int, int, int, int]:
    """Convert normalized YOLO xyxy (0..1) to pixel (left, top, width, height)."""
    x1, y1, x2, y2 = xyxy
    left = int(x1 * img_w)
    top = int(y1 * img_h)
    right = int(x2 * img_w)
    bottom = int(y2 * img_h)
    return (left, top, right - left, bottom - top)
