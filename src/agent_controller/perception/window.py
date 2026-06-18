from dataclasses import dataclass
from typing import Tuple
import logging

logger = logging.getLogger(__name__)

DEFAULT_SCREEN_WIDTH = 1920
DEFAULT_SCREEN_HEIGHT = 1080


@dataclass
class WindowInfo:
    """Information about a window.

    Attributes:
        title: The window title.
        rect: A tuple of (left, top, width, height) in screen coordinates.
        is_active: Whether the window is currently active.
    """
    title: str
    rect: Tuple[int, int, int, int]
    is_active: bool = True


def get_screen_size() -> Tuple[int, int]:
    try:
        import win32api
        return win32api.GetSystemMetrics(0), win32api.GetSystemMetrics(1)
    except Exception:
        logger.warning(
            "Failed to get screen size via win32api, falling back to defaults (%s, %s)",
            DEFAULT_SCREEN_WIDTH, DEFAULT_SCREEN_HEIGHT,
        )
        return DEFAULT_SCREEN_WIDTH, DEFAULT_SCREEN_HEIGHT


def get_active_window() -> WindowInfo:
    try:
        import pygetwindow as gw
        win = gw.getActiveWindow()
        if win is None:
            return WindowInfo(title="", rect=(0, 0, DEFAULT_SCREEN_WIDTH, DEFAULT_SCREEN_HEIGHT))
        return WindowInfo(title=win.title, rect=(win.left, win.top, win.width, win.height))
    except Exception:
        logger.warning("Failed to get active window, returning default WindowInfo")
        return WindowInfo(title="", rect=(0, 0, DEFAULT_SCREEN_WIDTH, DEFAULT_SCREEN_HEIGHT))
