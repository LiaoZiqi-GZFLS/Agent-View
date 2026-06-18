from typing import Optional

import mss
from PIL import Image


class ScreenshotCapture:
    def __init__(self, monitor_index: Optional[int] = None):
        self.monitor_index = monitor_index

    def capture(self) -> Image.Image:
        with mss.MSS() as sct:
            monitor = sct.monitors[self.monitor_index] if self.monitor_index is not None else sct.monitors[1]
            raw = sct.grab(monitor)
            return Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
