import shutil
import subprocess
import time
from typing import List, Optional, Tuple

import pyautogui
import pyperclip

from agent_controller.action.scaling import CoordinateScaler


class ActionExecutor:
    def __init__(self, fail_safe: bool = True, scaler: Optional[CoordinateScaler] = None):
        pyautogui.FAILSAFE = fail_safe
        # None means detect lazily on first coordinate action, avoiding a
        # screen measurement at import time.
        self._scaler = scaler

    def _get_scaler(self) -> CoordinateScaler:
        if self._scaler is None:
            self._scaler = CoordinateScaler.detect()
        return self._scaler

    def _to_logical(self, x: int, y: int) -> Tuple[int, int]:
        return self._get_scaler().to_logical(x, y)

    def click(self, x: int, y: int, button: str = "left", clicks: int = 1) -> None:
        lx, ly = self._to_logical(x, y)
        pyautogui.click(x=lx, y=ly, button=button, clicks=clicks)

    def move_to(self, x: int, y: int) -> None:
        lx, ly = self._to_logical(x, y)
        pyautogui.moveTo(lx, ly)

    def drag(
        self,
        start: Tuple[int, int],
        end: Tuple[int, int],
        duration: float = 0.4,
        button: str = "left",
    ) -> None:
        """Press at ``start``, move to ``end`` over ``duration`` seconds, release.

        A non-zero ``duration`` makes the drag smooth, which is what scrollbar
        thumbs and other drag-sensitive widgets need to track the pointer.
        """
        sx, sy = self._to_logical(start[0], start[1])
        ex, ey = self._to_logical(end[0], end[1])
        pyautogui.moveTo(sx, sy)
        pyautogui.dragTo(ex, ey, duration=duration, button=button)

    def long_press(
        self, x: int, y: int, duration: float = 1.0, button: str = "left"
    ) -> None:
        """Hold the mouse button down at (x, y) for ``duration`` seconds."""
        lx, ly = self._to_logical(x, y)
        pyautogui.moveTo(lx, ly)
        pyautogui.mouseDown(x=lx, y=ly, button=button)
        try:
            time.sleep(duration)
        finally:
            pyautogui.mouseUp(x=lx, y=ly, button=button)

    def scroll(self, x: int, y: int, clicks: int) -> None:
        lx, ly = self._to_logical(x, y)
        pyautogui.moveTo(lx, ly)
        pyautogui.scroll(clicks, lx, ly)

    def scroll_current(self, clicks: int) -> None:
        """Scroll at the current pointer position without moving it.

        Used when no target is given; positive ``clicks`` scroll up, negative down.
        """
        pyautogui.scroll(clicks)

    def type_text(self, text: str, interval: float = 0.01) -> None:
        pyautogui.typewrite(text, interval=interval)

    def press_key(self, key: str) -> None:
        pyautogui.press(key)

    def hotkey(self, keys: List[str]) -> None:
        pyautogui.hotkey(*keys)

    def launch_app(self, name_or_path: str) -> None:
        if shutil.which(name_or_path):
            subprocess.Popen([name_or_path])
        else:
            subprocess.Popen(["cmd", "/c", "start", "", name_or_path])

    def get_clipboard(self) -> str:
        return pyperclip.paste()

    def set_clipboard(self, text: str) -> None:
        pyperclip.copy(text)

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)
