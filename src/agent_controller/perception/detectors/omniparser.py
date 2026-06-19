import logging
from typing import List, Optional

from PIL import Image

from agent_controller.perception.detector import BaseDetector, UIElement

logger = logging.getLogger(__name__)


class OmniParserDetector(BaseDetector):
    """High-accuracy UI detector backed by Microsoft OmniParser.

    The model (icon detection + captioning, ~2-3GB) is loaded lazily on the
    first ``detect`` call. transformers/torch and the weights are optional
    dependencies; if they are missing a clear RuntimeError is raised instead
    of an opaque ImportError.
    """

    def __init__(self, model_id: str = "microsoft/OmniParser-v2.0"):
        self.model_id = model_id
        self._model: Optional[object] = None

    def _load_model(self) -> object:
        # Real loading logic: transformers / OmniParser pipeline. This is the
        # integration point; environments without the weights raise ImportError
        # here, which detect() converts into an actionable RuntimeError.
        from transformers import AutoModelForObjectDetection  # noqa: F401

        raise ImportError(
            "OmniParser weights/pipeline not yet wired; install transformers "
            "and configure model weights to enable this backend."
        )

    def detect(self, image: Image.Image) -> List[UIElement]:
        if self._model is None:
            try:
                self._model = self._load_model()
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    "OmniParser backend unavailable: "
                    f"{exc}. Use DETECTOR_BACKEND=opencv as a fallback."
                ) from exc
        # Placeholder: real implementation will map model output to UIElements.
        raise RuntimeError(
            "OmniParser inference not implemented; model loaded but mapping "
            "to UIElement is pending."
        )
