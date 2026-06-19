import logging
import os
from typing import List, Optional

from PIL import Image

from agent_controller.perception.detector import BaseDetector, UIElement
from agent_controller.perception.detectors.icon_caption import IconCaptioner
from agent_controller.perception.detectors.icon_detect import IconDetector

logger = logging.getLogger(__name__)


def _resolve_device(device: str) -> str:
    """Resolve "auto" to cuda when available, else cpu."""
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


class OmniParserDetector(BaseDetector):
    """OmniParser v2 detector: YOLOv8 icon_detect + optional Florence-2 caption.

    Detection (YOLO) is always run; captioning (Florence-2) is optional and,
    if it fails, degrades to detection-only rather than failing the whole call.
    """

    def __init__(
        self,
        weights_dir: Optional[str] = None,
        enable_caption: Optional[bool] = None,
        device: Optional[str] = None,
    ):
        from agent_controller.config import settings

        weights_dir = (
            weights_dir if weights_dir is not None else settings.omniparser_weights_dir
        )
        self.enable_caption = (
            enable_caption
            if enable_caption is not None
            else settings.omniparser_enable_caption
        )
        resolved = _resolve_device(device or settings.omniparser_device)

        det_weights = os.path.join(weights_dir, "icon_detect", "model.pt")
        cap_weights = os.path.join(weights_dir, "icon_caption_florence")

        self._detector = IconDetector(weights_path=det_weights, device=resolved)
        self._captioner = IconCaptioner(weights_path=cap_weights, device=resolved)

    def detect(self, image: Image.Image) -> List[UIElement]:
        detections = self._detector.detect(image)
        if not detections:
            return []

        captions: List[str] = []
        if self.enable_caption:
            try:
                captions = self._captioner.caption(
                    image, [d.bbox for d in detections]
                )
            except Exception as exc:  # noqa: BLE001 - caption is best-effort
                logger.warning(
                    "Florence-2 captioning failed (%s); degrading to detection-only",
                    exc,
                )
                captions = []

        elements: List[UIElement] = []
        for i, d in enumerate(detections):
            text = captions[i] if i < len(captions) else ""
            elements.append(
                UIElement(type="icon", bbox=d.bbox, confidence=d.confidence, text=text)
            )
        return elements
