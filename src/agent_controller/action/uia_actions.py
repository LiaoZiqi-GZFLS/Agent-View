"""UIA pattern-based actions for native Windows controls.

Best-effort: any failure returns ``False`` so the caller can fall back to
pyautogui. All ``uiautomation`` imports are lazy and Windows-only.
"""
import logging
import sys
from typing import Optional, Tuple

from agent_controller.perception.detector import UIElement

logger = logging.getLogger(__name__)

# Cap the UIA tree walk at the same depth/node count used by perception so the
# per-action cost stays bounded.
_MAX_DEPTH = 8
_MAX_NODES = 300


def _lazy_import_uiautomation():
    """Lazy import uiautomation; return ``None`` on non-Windows or failure."""
    if sys.platform != "win32":
        return None
    try:
        import uiautomation

        return uiautomation
    except Exception:  # noqa: BLE001
        return None


def _get_pattern(node, getter_name: str):
    """Call ``node.<getter_name>()`` defensively; return the pattern or None."""
    getter = getattr(node, getter_name, None)
    if getter is None:
        return None
    try:
        return getter()
    except Exception:  # noqa: BLE001
        return None


def _read_attr(obj, *names):
    """Read the first present attribute, calling it if it's a method.

    A value of ``0`` / ``""`` / ``False`` is returned as-is; only missing
    attributes or access/call errors are skipped.
    """
    for name in names:
        try:
            attr = getattr(obj, name)
        except Exception:  # noqa: BLE001
            continue
        if attr is None:
            continue
        if callable(attr):
            try:
                attr = attr()
            except Exception:  # noqa: BLE001
                continue
        if attr is None:
            continue
        return attr
    return None


def _control_type_for_element_type(element_type: str) -> Optional[str]:
    """Map our element type to the UIA ControlTypeName we expect in the tree."""
    mapping = {
        "button": "ButtonControl",
        "window_button": "ButtonControl",
        "checkbox": "CheckBoxControl",
        "radio": "RadioButtonControl",
        "input": "EditControl",
        "combobox": "ComboBoxControl",
        "slider": "SliderControl",
        "scrollbar": "ScrollBarControl",
    }
    return mapping.get(element_type)


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Intersection-over-union of two (left, top, width, height) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def _bbox_from_rect(rect, scale: float) -> Optional[Tuple[int, int, int, int]]:
    """Convert a UIA rect to a physical-pixel bbox, mirroring uia_controls."""
    try:
        if hasattr(rect, "left"):
            left, top, right, bottom = rect.left, rect.top, rect.right, rect.bottom
        else:
            left, top, right, bottom = rect
    except Exception:  # noqa: BLE001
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


def _text_matches(element_text: str, uia_name: str, element_type: str) -> bool:
    """Best-effort text match between our stored text and the live UIA name."""
    if not element_text:
        # If we stored no text, we rely on bbox + type.
        return True
    element_lower = element_text.strip().lower()
    uia_lower = (uia_name or "").strip().lower()
    if not uia_lower:
        return False
    if element_lower == uia_lower:
        return True
    # Window-button labels like "Close" may be suffixed ("Close Notepad").
    if element_type == "window_button" and element_lower in uia_lower:
        return True
    return False


def _find_uia_element(
    uia, element: UIElement, scale: float
) -> Optional:
    """Find the live UIA control matching ``element`` in the foreground window."""
    expected_type = _control_type_for_element_type(element.type)
    if expected_type is None:
        return None

    try:
        root = uia.GetForegroundControl()
    except Exception:  # noqa: BLE001
        return None
    if root is None:
        return None

    best = None
    best_iou = 0.0
    # IoU threshold; also accept a strong text match at lower IoU.
    iou_threshold = 0.5

    stack = [(root, 0)]
    seen = 0
    while stack and seen < _MAX_NODES:
        node, depth = stack.pop()
        seen += 1
        try:
            node_type = node.ControlTypeName
            node_name = node.Name
            rect = node.BoundingRectangle
            children = node.GetChildren() if depth < _MAX_DEPTH else []
        except Exception:  # noqa: BLE001 - skip broken nodes
            continue

        if node_type != expected_type:
            stack.extend((c, depth + 1) for c in reversed(children))
            continue

        if not _text_matches(element.text, node_name, element.type):
            stack.extend((c, depth + 1) for c in reversed(children))
            continue

        node_bbox = _bbox_from_rect(rect, scale)
        if node_bbox is None:
            stack.extend((c, depth + 1) for c in reversed(children))
            continue

        iou = _iou(element.bbox, node_bbox)
        if iou > best_iou:
            best_iou = iou
            best = node

        stack.extend((c, depth + 1) for c in reversed(children))

    if best_iou >= iou_threshold:
        return best
    # Allow a text+type exact match to win even with weak overlap (handles minor
    # rect drift between perception and action).
    if best is not None and element.text and best_iou > 0:
        return best
    return None


# --- Pattern primitives -----------------------------------------------------


def uia_invoke(node) -> bool:
    pattern = _get_pattern(node, "GetInvokePattern")
    if pattern is None:
        return False
    try:
        pattern.Invoke()
        return True
    except Exception as exc:  # noqa: BLE001
        logger.debug("UIA InvokePattern failed: %s", exc)
        return False


# Backward-compatible alias used by tests and external callers.
uia_click = uia_invoke


def uia_toggle(node) -> bool:
    pattern = _get_pattern(node, "GetTogglePattern")
    if pattern is None:
        return False
    try:
        pattern.Toggle()
        return True
    except Exception as exc:  # noqa: BLE001
        logger.debug("UIA TogglePattern failed: %s", exc)
        return False


def uia_select(node) -> bool:
    pattern = _get_pattern(node, "GetSelectionItemPattern")
    if pattern is None:
        return False
    try:
        pattern.Select()
        return True
    except Exception as exc:  # noqa: BLE001
        logger.debug("UIA SelectionItemPattern failed: %s", exc)
        return False


def uia_set_value(node, value: str) -> bool:
    pattern = _get_pattern(node, "GetValuePattern")
    if pattern is None:
        return False
    try:
        pattern.SetValue(value)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.debug("UIA ValuePattern.SetValue failed: %s", exc)
        return False


def uia_expand(node, expand: bool = True) -> bool:
    pattern = _get_pattern(node, "GetExpandCollapsePattern")
    if pattern is None:
        return False
    try:
        state = _read_attr(pattern, "ExpandCollapseState", "CurrentExpandCollapseState")
        is_expanded = state == 1 if state is not None else False
        if expand and not is_expanded:
            pattern.Expand()
        elif not expand and is_expanded:
            pattern.Collapse()
        return True
    except Exception as exc:  # noqa: BLE001
        logger.debug("UIA ExpandCollapsePattern failed: %s", exc)
        return False


def uia_range_set_value(node, value: float) -> bool:
    pattern = _get_pattern(node, "GetRangeValuePattern")
    if pattern is None:
        return False
    try:
        pattern.SetValue(value)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.debug("UIA RangeValuePattern.SetValue failed: %s", exc)
        return False


# --- Dispatcher -------------------------------------------------------------


def try_uia_action(element: UIElement, action: str, **kwargs) -> bool:
    """Try to perform a UIA pattern action for ``element``.

    Returns ``True`` if the action succeeded, ``False`` to fall back to
    pyautogui.
    """
    uia = _lazy_import_uiautomation()
    if uia is None:
        return False

    # Scale here is only used to compare bboxes; if detection used the wrong
    # global scale, IoU may drop, but a text+type match still allows fallback.
    from agent_controller.action.scaling import CoordinateScaler

    scale = CoordinateScaler.detect().scale
    node = _find_uia_element(uia, element, scale)
    if node is None:
        return False

    if action == "click":
        if uia_invoke(node):
            return True
        if element.type == "checkbox" and uia_toggle(node):
            return True
        if element.type == "radio" and uia_select(node):
            return True
        if element.type == "combobox" and uia_expand(node, expand=True):
            return True
        return False
    if action == "set_value":
        return uia_set_value(node, kwargs.get("value", ""))
    if action == "range_set_value":
        return uia_range_set_value(node, float(kwargs.get("value", 0)))
    return False
