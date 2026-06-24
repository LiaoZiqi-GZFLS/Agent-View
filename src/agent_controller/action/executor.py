import shutil
import subprocess
import sys
import time
from typing import List, Optional, Tuple

import pyautogui
import pyperclip

from agent_controller.action.scaling import CoordinateScaler
from agent_controller.perception.detector import UIElement


def _try_uia_action(element: Optional[UIElement], action: str, **kwargs) -> bool:
    """Best-effort UIA action; returns True if handled."""
    if element is None:
        return False
    try:
        from agent_controller.action.uia_actions import try_uia_action

        return try_uia_action(element, action, **kwargs)
    except Exception:  # noqa: BLE001
        return False


class ActionExecutor:
    def __init__(
        self,
        fail_safe: bool = True,
        scaler: Optional[CoordinateScaler] = None,
        prefer_uia: bool = False,
        per_monitor_dpi: bool = False,
    ):
        pyautogui.FAILSAFE = fail_safe
        # An explicit scaler overrides per-monitor logic (backward-compat/tests).
        self._scaler = scaler
        self.prefer_uia = prefer_uia
        self.per_monitor_dpi = per_monitor_dpi

    def _get_scaler(self) -> CoordinateScaler:
        if self._scaler is None:
            self._scaler = CoordinateScaler.detect()
        return self._scaler

    def _to_logical(self, x: int, y: int) -> Tuple[int, int]:
        if self._scaler is not None:
            return self._scaler.to_logical(x, y)
        if self.per_monitor_dpi:
            return CoordinateScaler.for_point(x, y).to_logical(x, y)
        return self._get_scaler().to_logical(x, y)

    def click(
        self,
        x: int,
        y: int,
        button: str = "left",
        clicks: int = 1,
        ui_element: Optional[UIElement] = None,
    ) -> None:
        if (
            self.prefer_uia
            and button == "left"
            and clicks == 1
            and _try_uia_action(ui_element, "click")
        ):
            return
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
        ui_element: Optional[UIElement] = None,
    ) -> None:
        if self.prefer_uia and ui_element is not None and ui_element.type == "slider":
            target_value = self._slider_value_from_end(ui_element, end)
            if target_value is not None and _try_uia_action(
                ui_element, "range_set_value", value=target_value
            ):
                return
        sx, sy = self._to_logical(start[0], start[1])
        ex, ey = self._to_logical(end[0], end[1])
        pyautogui.moveTo(sx, sy)
        pyautogui.dragTo(ex, ey, duration=duration, button=button)

    def _slider_value_from_end(
        self, element: UIElement, end: Tuple[int, int]
    ) -> Optional[float]:
        """Map a drag end coordinate to a slider RangeValue, or None.

        Linear interpolation along the slider's major axis. Assumes a horizontal
        slider if width >= height, otherwise vertical.
        """
        try:
            import uiautomation
        except Exception:  # noqa: BLE001
            return None
        try:
            scale = CoordinateScaler.detect().scale
            from agent_controller.action.uia_actions import _find_uia_element

            node = _find_uia_element(uiautomation, element, scale)
            if node is None:
                return None
            pattern = node.GetRangeValuePattern()
            if pattern is None:
                return None
            minimum = getattr(pattern, "Minimum", None)
            maximum = getattr(pattern, "Maximum", None)
            if callable(minimum):
                minimum = minimum()
            if callable(maximum):
                maximum = maximum()
            if minimum is None or maximum is None:
                return None
            ex, ey = end
            x, y, w, h = element.bbox
            if w >= h:
                # Horizontal: value mapped to x span.
                if w == 0:
                    return None
                ratio = (ex - x) / w
            else:
                if h == 0:
                    return None
                ratio = (ey - y) / h
            ratio = max(0.0, min(1.0, ratio))
            return minimum + ratio * (maximum - minimum)
        except Exception as exc:  # noqa: BLE001
            logger = __import__("logging").getLogger(__name__)
            logger.debug("Slider value computation failed: %s", exc)
            return None

    def long_press(
        self,
        x: int,
        y: int,
        duration: float = 1.0,
        button: str = "left",
        ui_element: Optional[UIElement] = None,
    ) -> None:
        lx, ly = self._to_logical(x, y)
        pyautogui.moveTo(lx, ly)
        pyautogui.mouseDown(x=lx, y=ly, button=button)
        try:
            time.sleep(duration)
        finally:
            pyautogui.mouseUp(x=lx, y=ly, button=button)

    def scroll(
        self,
        x: int,
        y: int,
        clicks: int,
        ui_element: Optional[UIElement] = None,
    ) -> None:
        lx, ly = self._to_logical(x, y)
        pyautogui.moveTo(lx, ly)
        pyautogui.scroll(clicks, lx, ly)

    def scroll_current(self, clicks: int) -> None:
        """Scroll at the current pointer position without moving it.

        Used when no target is given; positive ``clicks`` scroll up, negative down.
        """
        pyautogui.scroll(clicks)

    def type_text(
        self, text: str, interval: float = 0.01, ui_element: Optional[UIElement] = None
    ) -> None:
        if (
            self.prefer_uia
            and ui_element is not None
            and ui_element.type in ("input", "combobox")
            and _try_uia_action(ui_element, "set_value", value=text)
        ):
            return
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
