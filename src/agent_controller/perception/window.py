from dataclasses import dataclass
from typing import Tuple


@dataclass
class WindowInfo:
    title: str
    rect: Tuple[int, int, int, int]
    is_active: bool = True


def get_screen_size() -> Tuple[int, int]:
    try:
        import pygetwindow as gw
        try:
            import win32api
            return win32api.GetSystemMetrics(0), win32api.GetSystemMetrics(1)
        except Exception:
            return 1920, 1080
    except Exception:
        return 1920, 1080


def get_active_window() -> WindowInfo:
    try:
        import pygetwindow as gw
        win = gw.getActiveWindow()
        if win is None:
            return WindowInfo(title="", rect=(0, 0, *get_screen_size()))
        return WindowInfo(title=win.title, rect=(win.left, win.top, win.width, win.height))
    except Exception:
        return WindowInfo(title="", rect=(0, 0, *get_screen_size()))
