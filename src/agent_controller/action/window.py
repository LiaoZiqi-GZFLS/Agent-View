"""Window management helpers (Windows-only via win32gui). Best-effort:
any error returns [] / False rather than raising."""

from __future__ import annotations

import sys
from typing import List, Optional, Tuple


def list_windows() -> List[Tuple[int, str]]:
    """Return [(hwnd, title), ...] for visible windows with non-empty titles."""
    if sys.platform != "win32":
        return []
    try:
        import win32gui
    except Exception:  # noqa: BLE001
        return []

    results: List[Tuple[int, str]] = []

    def _enum(hwnd, _ctx):
        try:
            if win32gui.IsWindowVisible(hwnd):
                title = win32gui.GetWindowText(hwnd)
                if title:
                    results.append((hwnd, title))
        except Exception:  # noqa: BLE001
            pass
        return True  # keep enumerating (some pywin32 builds stop on falsy)

    try:
        win32gui.EnumWindows(_enum, None)
    except Exception:  # noqa: BLE001
        pass
    return results


def _find_hwnd(title: str) -> Optional[int]:
    """Find first window whose title contains ``title`` (substring match)."""
    if sys.platform != "win32":
        return None
    try:
        import win32gui
    except Exception:  # noqa: BLE001
        return None

    found: Optional[int] = None

    def _enum(hwnd, _ctx):
        nonlocal found
        if found is not None:
            return True
        try:
            if win32gui.IsWindowVisible(hwnd):
                wtitle = win32gui.GetWindowText(hwnd)
                if title in wtitle:
                    found = hwnd
        except Exception:  # noqa: BLE001
            pass
        return True  # keep enumerating (some pywin32 builds stop on falsy)

    try:
        win32gui.EnumWindows(_enum, None)
    except Exception:  # noqa: BLE001
        pass
    return found


def focus_window(title: str) -> bool:
    """Bring window with matching title to foreground."""
    if sys.platform != "win32":
        return False
    try:
        import win32gui
    except Exception:  # noqa: BLE001
        return False
    hwnd = _find_hwnd(title)
    if hwnd is None:
        return False
    try:
        win32gui.SetForegroundWindow(hwnd)
        return True
    except Exception:  # noqa: BLE001
        return False


def resize_window(
    title: str = "", x: int = 0, y: int = 0, width: int = 800, height: int = 600
) -> bool:
    """Move/resize a window. If title is empty, use the foreground window."""
    if sys.platform != "win32":
        return False
    try:
        import win32gui
    except Exception:  # noqa: BLE001
        return False
    if title:
        hwnd = _find_hwnd(title)
    else:
        try:
            hwnd = win32gui.GetForegroundWindow()
        except Exception:  # noqa: BLE001
            hwnd = None
    if not hwnd:  # None or 0 (no foreground window)
        return False
    try:
        win32gui.MoveWindow(hwnd, x, y, width, height, True)
        return True
    except Exception:  # noqa: BLE001
        return False
