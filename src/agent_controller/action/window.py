"""Window management helpers (Windows-only via win32gui). Best-effort:
any error returns [] / False rather than raising."""

from __future__ import annotations

import contextlib
import sys
import time
from typing import Iterator, List, Optional, Set, Tuple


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


def get_own_hwnd() -> Optional[int]:
    """Best-effort: find this process's own top-level window HWND (Windows-only).

    Builds a PID set of the current process and its ancestors, then returns the
    first visible top-level window belonging to any of those PIDs. Falls back to
    the console window. Returns ``None`` on non-Windows or any error.

    For modern terminal hosts (Windows Terminal, VS Code, ConEmu, etc.) the
    Python process usually has no own top-level window; we therefore also match
    visible windows whose title contains one of the known terminal keywords.
    """
    if sys.platform != "win32":
        return None
    try:
        import win32gui
        import win32process
    except Exception:  # noqa: BLE001
        return None

    import os

    pids: Set[int] = {os.getpid()}
    try:
        import psutil

        for parent in psutil.Process().parents():
            try:
                pids.add(parent.pid)
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass  # fall back to current PID only

    # Known terminal host / shell title keywords. These are matched last after
    # an exact PID hit, to avoid hiding unrelated windows.
    TERMINAL_KEYWORDS = (
        "python", "agent-controller", "agent_controller", "cli", "cmd", "powershell",
        "pwsh", "Windows Terminal", "WindowsTerminal", "终端", "Console", "Anaconda",
        "Miniconda", "Visual Studio Code", "Code", "ConEmu", "Cmder", "WezTerm",
        "Alacritty", "Hyper", "Tabby", "Fluent Terminal",
    )

    found: Optional[int] = None
    fallback: Optional[int] = None

    def _enum(hwnd, _ctx):
        nonlocal found, fallback
        if found is not None:
            return True
        try:
            if not win32gui.IsWindowVisible(hwnd):
                return True
            title = win32gui.GetWindowText(hwnd)
            _tid, pid = win32process.GetWindowThreadProcessId(hwnd)
            if pid in pids:
                found = hwnd
                return False  # stop: exact PID match wins
            # Fallback: same title keyword and no better candidate yet.
            if fallback is None and title:
                low = title.lower()
                if any(kw.lower() in low for kw in TERMINAL_KEYWORDS):
                    fallback = hwnd
        except Exception:  # noqa: BLE001
            pass
        return True

    try:
        win32gui.EnumWindows(_enum, None)
    except Exception:  # noqa: BLE001
        pass

    if found is not None:
        return found
    if fallback is not None:
        return fallback

    # Last resort: the console window if it belongs to one of our PIDs.
    try:
        get_console = getattr(win32gui, "GetConsoleWindow", None)
        if get_console is None:
            try:
                import win32console

                get_console = win32console.GetConsoleWindow
            except Exception:  # noqa: BLE001
                get_console = None
        console = get_console() if get_console is not None else 0
        if console:
            _tid, pid = win32process.GetWindowThreadProcessId(console)
            if pid in pids:
                return console
    except Exception:  # noqa: BLE001
        pass

    return None


@contextlib.contextmanager
def hidden_own_window() -> Iterator[None]:
    """Hide this process's own window for the duration of the block, then restore.

    Best-effort: if the own window can't be found, or any error occurs before the
    body runs, the context is still usable (yields) and no restore is attempted.
    The window is only restored if it was visible before hiding.
    """
    hwnd = get_own_hwnd()
    if hwnd is None:
        yield
        return

    try:
        import win32con
        import win32gui
    except Exception:  # noqa: BLE001
        yield
        return

    was_visible = False
    try:
        was_visible = bool(win32gui.IsWindowVisible(hwnd))
        if was_visible:
            win32gui.ShowWindow(hwnd, win32con.SW_HIDE)
            # Poll briefly (up to ~500ms) until it reports hidden. Modern
            # terminal hosts (Windows Terminal, VS Code) need extra time for
            # the DWM/compositor to remove the window from the screenshot.
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline:
                try:
                    if not win32gui.IsWindowVisible(hwnd):
                        break
                except Exception:  # noqa: BLE001
                    break
                time.sleep(0.01)
            # Additional settle time for the compositor (best-effort).
            time.sleep(0.05)
    except Exception:  # noqa: BLE001
        # Something went wrong before yielding; keep the context usable and skip
        # restore (we can't be sure the window state is what we recorded).
        yield
        return

    try:
        yield
    finally:
        if was_visible:
            try:
                win32gui.ShowWindow(hwnd, win32con.SW_SHOW)
            except Exception:  # noqa: BLE001
                pass
