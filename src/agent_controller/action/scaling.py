import logging
from dataclasses import dataclass
from typing import Tuple

logger = logging.getLogger(__name__)


def _measure_scale() -> float:
    """Measure physical/logical pixel ratio.

    mss captures physical pixels; pyautogui clicks in logical coordinates.
    On a 150% display a 2880px-wide monitor reports 1920 logical px, so the
    scale is 2880 / 1920 = 1.5. Detected bboxes are physical; dividing by the
    scale converts them to the logical coordinates pyautogui expects.
    """
    import mss
    import pyautogui

    with mss.MSS() as sct:
        physical_width = sct.monitors[1]["width"]
    logical_width = pyautogui.size().width
    if not logical_width:
        return 1.0
    return physical_width / logical_width


@dataclass
class CoordinateScaler:
    """Convert physical-pixel coordinates to logical click coordinates."""

    scale: float = 1.0

    @classmethod
    def detect(cls) -> "CoordinateScaler":
        """Detect the display scale, falling back to identity on any error."""
        try:
            scale = _measure_scale()
            if scale <= 0:
                scale = 1.0
            return cls(scale=scale)
        except Exception as exc:  # noqa: BLE001 - any failure → identity
            logger.warning("DPI scale detection failed (%s); using 1.0", exc)
            return cls(scale=1.0)

    def to_logical(self, x: int, y: int) -> Tuple[int, int]:
        return int(x / self.scale), int(y / self.scale)
