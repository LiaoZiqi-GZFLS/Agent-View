from typing import Optional

import mss
from PIL import Image


class ScreenshotCapture:
    """Capture screenshots using the mss library.

    Args:
        monitor_index: The monitor to capture.
            - ``None`` (default): capture the primary monitor (index 1 in mss).
            - ``0``: capture all monitors combined (the virtual screen).
            - ``1``, ``2``, ...: capture a specific monitor.
    """

    def __init__(self, monitor_index: Optional[int] = None):
        self.monitor_index = monitor_index

    def capture(self) -> Image.Image:
        """Take a screenshot and return it as a PIL Image.

        Raises:
            IndexError: If ``monitor_index`` is out of bounds for the
                available monitors.
        """
        with mss.MSS() as sct:
            if self.monitor_index is not None:
                if self.monitor_index < 0 or self.monitor_index >= len(sct.monitors):
                    raise IndexError(
                        f"monitor_index={self.monitor_index} is out of bounds "
                        f"(valid range: 0 to {len(sct.monitors) - 1})"
                    )
                monitor = sct.monitors[self.monitor_index]
            else:
                monitor = sct.monitors[1]
            raw = sct.grab(monitor)
            return Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
