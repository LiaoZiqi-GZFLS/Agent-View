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


class IconDetector:
    """YOLOv8 (OmniParser icon_detect) wrapper with lazy loading.

    Loads ``weights/icon_detect/model.pt`` on first ``detect`` call. Requires
    the ``ultralytics`` package; raises a clear RuntimeError when the package
    or weights are missing.
    """

    def __init__(self, weights_path: str, device: str = "cpu", conf: float = 0.05):
        self.weights_path = weights_path
        self.device = device
        self.conf = conf
        self._model: Optional[object] = None

    def _load(self) -> object:
        if not os.path.exists(self.weights_path):
            raise RuntimeError(
                f"icon_detect weights not found at {self.weights_path}. "
                "Run scripts/download_omniparser_weights.py first."
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is required for the OmniParser detector backend. "
                "Install it with `pip install ultralytics`, or use "
                "DETECTOR_BACKEND=opencv as a fallback."
            ) from exc
        return YOLO(self.weights_path)

    def detect(self, image: Image.Image) -> List[Detection]:
        if self._model is None:
            self._model = self._load()
        img_w, img_h = image.size
        results = self._model.predict(
            image, conf=self.conf, device=self.device, verbose=False
        )
        detections: List[Detection] = []
        for r in results:
            boxes = getattr(r, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            for box in boxes:
                # ultralytics provides normalized xyxy: box.xyxyn -> tensor (1,4)
                xyxy = tuple(float(v) for v in box.xyxyn[0].tolist())
                conf = float(box.conf[0]) if box.conf is not None else 0.0
                detections.append(
                    Detection(
                        bbox=_yolo_xyxy_to_bbox(xyxy, img_w, img_h),
                        confidence=conf,
                    )
                )
        return detections
