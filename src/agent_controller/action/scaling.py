"""Coordinate scaling: physical pixels (detection) -> logical coords (pyautogui)."""
import logging
import sys
from dataclasses import dataclass
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


def _measure_scale() -> float:
    """Measure physical/logical pixel ratio for the primary monitor."""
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

    @classmethod
    def for_window(cls, hwnd: int) -> "CoordinateScaler":
        """Return a scaler for the monitor containing ``hwnd``.

        Falls back to :meth:`detect` on non-Windows, missing APIs, or a zero
        handle.
        """
        scale = _scale_for_window(hwnd) if hwnd else None
        if scale is None:
            return cls.detect()
        return cls(scale=scale)

    @classmethod
    def for_point(cls, x: int, y: int) -> "CoordinateScaler":
        """Return a scaler for the monitor containing ``(x, y)``.

        Falls back to :meth:`detect` on non-Windows or missing APIs.
        """
        scale = _scale_for_point(x, y)
        if scale is None:
            return cls.detect()
        return cls(scale=scale)

    def to_logical(self, x: int, y: int) -> Tuple[int, int]:
        return int(x / self.scale), int(y / self.scale)


# --- Per-monitor DPI helpers (Windows-only) ---------------------------------

_MONITOR_CACHE: dict = {}


def _scale_for_window(hwnd: int) -> Optional[float]:
    """Return scale for the monitor containing ``hwnd``; None on failure."""
    if sys.platform != "win32" or not hwnd:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        # Per-window DPI is simplest when available (Win10 1607+).
        try:
            dpi = user32.GetDpiForWindow(wintypes.HWND(hwnd))
            if dpi:
                return dpi / 96.0
        except Exception:  # noqa: BLE001 - older Windows / no API
            pass
        # Fallback: monitor DPI.
        hmon = user32.MonitorFromWindow(wintypes.HWND(hwnd), 2)  # MONITOR_DEFAULTTONEAREST
        if not hmon:
            return None
        return _scale_for_monitor_handle(hmon)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Per-window DPI lookup failed: %s", exc)
        return None


def _scale_for_point(x: int, y: int) -> Optional[float]:
    """Return scale for the monitor containing ``(x, y)``; None on failure."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        pt = wintypes.POINT(x, y)
        hmon = user32.MonitorFromPoint(pt, 2)  # MONITOR_DEFAULTTONEAREST
        if not hmon:
            return None
        return _scale_for_monitor_handle(hmon)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Per-point DPI lookup failed: %s", exc)
        return None


def _scale_for_monitor_handle(hmon) -> Optional[float]:
    """Map a monitor handle to scale via GetDpiForMonitor (Win8.1+)."""
    try:
        import ctypes
        from ctypes import wintypes

        shcore = ctypes.windll.shcore
        dpi_x = wintypes.UINT()
        dpi_y = wintypes.UINT()
        # MDT_EFFECTIVE_DPI = 0
        shcore.GetDpiForMonitor(wintypes.HMONITOR(hmon), 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y))
        scale = dpi_x.value / 96.0
        return scale if scale > 0 else None
    except Exception as exc:  # noqa: BLE001
        logger.debug("GetDpiForMonitor failed: %s", exc)
        return None