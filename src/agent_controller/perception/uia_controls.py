"""UIA-augmented perception: enumerate native Windows controls.

The pure-visual path (OCR + detector) is unreliable for thin, textless
scrollbars and small iconic titlebar buttons (minimize / maximize / close).
On Windows we ask the UI Automation tree for those controls directly and emit
them as :class:`UIElement` objects so they flow into the normal
``ScreenRepresentation`` markup (getting IDs like ``scroll_1`` / ``wbtn_close``).

Everything here is best-effort: on a non-Windows host, a missing
``uiautomation`` package, or any traversal error, ``enumerate_window_controls``
returns ``[]`` — it must never break a screenshot.

Coordinate space: the rest of the perception pipeline works in physical pixels
(``mss`` capture), and ``ActionExecutor`` divides every click coordinate by the
``CoordinateScaler`` ratio at action time. ``uiautomation``'s
``BoundingRectangle`` reports the same logical coordinate space that
``pyautogui`` clicks in (this process is non-DPI-aware by default, matching
``win32 GetWindowRect`` in ``window.py``). So we multiply UIA rects by the
display scale to express them in physical pixels; the executor then divides by
the same scale, round-tripping back to the correct logical point.
"""
import sys
from typing import List, Optional, Tuple

from agent_controller.perception.detector import UIElement

# How deep / wide to walk the UIA tree. Scrollbars and titlebar buttons live
# close to the window root, so a shallow capped walk is plenty and keeps the
# per-screenshot cost low.
_MAX_DEPTH = 8
_MAX_NODES = 300

# Confidence for UIA-sourced elements. Set high so that, on a dedup tie against
# a visual/OCR box covering the same widget, the UIA element (with reliable
# coordinates and a clean label) is the one kept.
_UIA_CONFIDENCE = 0.99

# Normalize localized titlebar-button names to a stable English label.
_WINDOW_BUTTON_LABELS = {
    "minimize": "Minimize",
    "maximize": "Maximize",
    "restore": "Restore",
    "close": "Close",
    "最小化": "Minimize",
    "最大化": "Maximize",
    "向下还原": "Restore",
    "还原": "Restore",
    "关闭": "Close",
}


def _normalize_window_button(name: str) -> Optional[str]:
    """Return a canonical window-button label, or None if ``name`` is not one."""
    if not name:
        return None
    key = name.strip().lower()
    if key in _WINDOW_BUTTON_LABELS:
        return _WINDOW_BUTTON_LABELS[key]
    # Some apps suffix the label, e.g. "Close Notepad". Match on a leading word,
    # requiring a trailing space so we don't misread a CJK label that merely
    # *starts* with a button word (e.g. "关闭标签页" / close-tab is not Close).
    for token, label in _WINDOW_BUTTON_LABELS.items():
        if key.startswith(token + " "):
            return label
    return None


def _rect_to_bbox(rect, scale: float) -> Optional[Tuple[int, int, int, int]]:
    """Convert a UIA BoundingRectangle to a scaled physical-pixel bbox.

    Accepts either a ``uiautomation.Rect``-like object (``.left/.top/.right/
    .bottom``) or a 4-tuple ``(left, top, right, bottom)``. Returns
    ``(left, top, width, height)`` in physical pixels, or None for a degenerate
    (zero-area / offscreen) rectangle.
    """
    try:
        if hasattr(rect, "left"):
            left, top, right, bottom = rect.left, rect.top, rect.right, rect.bottom
        else:
            left, top, right, bottom = rect
    except (TypeError, ValueError, AttributeError):
        return None
    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        return None
    return (
        round(left * scale),
        round(top * scale),
        round(width * scale),
        round(height * scale),
    )


def _classify(control_type: str, name: str) -> Optional[Tuple[str, str]]:
    """Map a UIA control to an (element_type, text) pair, or None to skip.

    Only the controls the visual path struggles with are kept: scrollbars,
    titlebar window buttons, and sliders. ``uiautomation`` reports control
    types with a trailing ``Control`` (e.g. ``ScrollBarControl``), so we strip
    that suffix before comparing.
    """
    if control_type.endswith("Control"):
        control_type = control_type[: -len("Control")]
    if control_type == "ScrollBar":
        return ("scrollbar", name or "")
    if control_type == "Slider":
        return ("slider", name or "")
    if control_type == "Button":
        label = _normalize_window_button(name)
        if label is not None:
            return ("window_button", label)
    return None


def _iter_nodes(root):
    """Yield (control_type, name, rect) for a capped walk of the UIA subtree."""
    stack = [(root, 0)]
    seen = 0
    while stack and seen < _MAX_NODES:
        current, depth = stack.pop()
        seen += 1
        try:
            control_type = current.ControlTypeName
            name = current.Name
            rect = current.BoundingRectangle
        except Exception:  # noqa: BLE001 - skip nodes that error on access
            continue
        yield control_type, name, rect
        if depth < _MAX_DEPTH:
            try:
                children = current.GetChildren()
            except Exception:  # noqa: BLE001
                children = []
            for child in reversed(children):
                stack.append((child, depth + 1))


def enumerate_window_controls(scale: Optional[float] = None) -> List[UIElement]:
    """Enumerate scrollbar / window-button / slider controls of the foreground window.

    Best-effort and Windows-only: returns ``[]`` on any other platform, if
    ``uiautomation`` is unavailable, or on any traversal error.

    Args:
        scale: Physical/logical pixel ratio. Defaults to a freshly detected
            :class:`CoordinateScaler` scale. Injected by tests.
    """
    if sys.platform != "win32":
        return []
    try:
        import uiautomation  # noqa: F401 - lazy, Windows-only
    except Exception:  # noqa: BLE001 - package missing / import failure
        return []

    if scale is None:
        try:
            from agent_controller.action.scaling import CoordinateScaler

            scale = CoordinateScaler.detect().scale
        except Exception:  # noqa: BLE001 - fall back to identity
            scale = 1.0

    try:
        root = uiautomation.GetForegroundControl()
    except Exception:  # noqa: BLE001
        root = None
    if root is None:
        return []

    elements: List[UIElement] = []
    try:
        for control_type, name, rect in _iter_nodes(root):
            classified = _classify(control_type, name)
            if classified is None:
                continue
            element_type, text = classified
            bbox = _rect_to_bbox(rect, scale)
            if bbox is None:
                continue
            elements.append(
                UIElement(
                    type=element_type,
                    bbox=bbox,
                    confidence=_UIA_CONFIDENCE,
                    text=text,
                )
            )
    except Exception:  # noqa: BLE001 - never break a screenshot
        return elements
    return elements
