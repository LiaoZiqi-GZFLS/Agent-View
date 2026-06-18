import shutil
import subprocess
import time
from typing import List, Tuple

import pyautogui
import pyperclip


class ActionExecutor:
    def __init__(self, fail_safe: bool = True):
        pyautogui.FAILSAFE = fail_safe

    def click(self, x: int, y: int, button: str = "left", clicks: int = 1) -> None:
        # pyautogui.click already moves to (x, y) first, so no separate move needed.
        pyautogui.click(x=x, y=y, button=button, clicks=clicks)

    def move_to(self, x: int, y: int) -> None:
        pyautogui.moveTo(x, y)

    def drag(self, start: Tuple[int, int], end: Tuple[int, int]) -> None:
        pyautogui.moveTo(start[0], start[1])
        pyautogui.dragTo(end[0], end[1])

    def scroll(self, x: int, y: int, clicks: int) -> None:
        self.move_to(x, y)
        pyautogui.scroll(clicks, x, y)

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
            # On Windows, use cmd's `start` builtin. The empty "" is the
            # window-title argument that `start` requires before the target.
            subprocess.Popen(["cmd", "/c", "start", "", name_or_path])

    def get_clipboard(self) -> str:
        return pyperclip.paste()

    def set_clipboard(self, text: str) -> None:
        pyperclip.copy(text)

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)
