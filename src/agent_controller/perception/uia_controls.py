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


def _classify(control_type: str, name: str, with_state: bool = False, full_tree: bool = False) -> Optional[Tuple[str, str]]:
    """Map a UIA control to an (element_type, text) pair, or None to skip.

    The default set is the controls the *visual* path struggles with: scrollbars,
    titlebar window buttons, and sliders. When ``with_state`` is true we also
    recognize the discrete interactive controls whose *state* the visual path
    cannot read (checkbox / radio / edit / combobox) so ``_read_state`` can
    attach it. ``uiautomation`` reports control types with a trailing
    ``Control`` (e.g. ``ScrollBarControl``), so we strip that suffix first.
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
    if with_state:
        if control_type == "CheckBox":
            return ("checkbox", name or "")
        if control_type == "RadioButton":
            return ("radio", name or "")
        if control_type == "Edit":
            return ("input", name or "")
        if control_type == "ComboBox":
            return ("combobox", name or "")
    if full_tree:
        label = (name or "").strip()
        ct = control_type or ""
        if ct in ("Button", "Hyperlink", "MenuItem",
                  "TabItem", "SplitButton"):
            return ("button", label)
        if ct in ("ListItem", "TreeItem"):
            return ("listitem", label)
    return None


# --- UIA pattern state reads ------------------------------------------------
# All best-effort: a missing getter, an unsupported pattern, or any access
# error yields "". Value access is ambiguous in the ``uiautomation`` API
# (property ``.Value`` vs method ``.CurrentValue()``), so ``_read_attr`` tries
# property-then-method, mirroring ``uia_server.py::_is_actionable``.

_VALUE_MAXLEN = 60


def _get_pattern(node, getter_name: str):
    """Call ``node.<getter_name>()`` defensively; return the pattern or None."""
    getter = getattr(node, getter_name, None)
    if getter is None:
        return None
    try:
        return getter()
    except Exception:  # noqa: BLE001 - pattern unsupported / access error
        return None


def _read_attr(obj, *names):
    """Read the first present attribute, calling it if it's a method.

    A value of ``0`` / ``""`` / ``False`` is returned as-is (valid state); only
    a missing attribute or an access/call error is skipped.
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


def _fmt_num(n) -> str:
    """Render a number as an int when integral, else compactly."""
    try:
        f = float(n)
    except (TypeError, ValueError):
        return str(n)
    return str(int(f)) if f.is_integer() else f"{f:g}"


def _toggle_state(node) -> str:
    pattern = _get_pattern(node, "GetTogglePattern")
    if pattern is None:
        return ""
    val = _read_attr(pattern, "ToggleState", "CurrentToggleState")
    if val is None:
        return ""
    try:
        iv = int(val)
    except (TypeError, ValueError):
        return ""
    return {0: "unchecked", 1: "checked", 2: "indeterminate"}.get(iv, "")


def _selection_state(node) -> str:
    pattern = _get_pattern(node, "GetSelectionItemPattern")
    if pattern is None:
        return ""
    val = _read_attr(pattern, "IsSelected", "CurrentIsSelected")
    if val is None:
        return ""
    return "selected" if val else "unselected"


def _value_text(node) -> str:
    pattern = _get_pattern(node, "GetValuePattern")
    if pattern is None:
        return ""
    val = _read_attr(pattern, "Value", "CurrentValue")
    if val is None:
        return ""
    text = str(val)
    if not text:
        return ""
    if len(text) > _VALUE_MAXLEN:
        text = text[:_VALUE_MAXLEN] + "…"
    return f'value="{text}"'


def _expand_state(node) -> str:
    pattern = _get_pattern(node, "GetExpandCollapsePattern")
    if pattern is None:
        return ""
    val = _read_attr(pattern, "ExpandCollapseState", "CurrentExpandCollapseState")
    if val is None:
        return ""
    try:
        iv = int(val)
    except (TypeError, ValueError):
        return ""
    # 3 == LeafNode -> no meaningful expand state.
    return {0: "collapsed", 1: "expanded", 2: "partially-expanded"}.get(iv, "")


def _combo_state(node) -> str:
    parts = [p for p in (_value_text(node), _expand_state(node)) if p]
    return "; ".join(parts)


def _range_state(node) -> str:
    pattern = _get_pattern(node, "GetRangeValuePattern")
    if pattern is None:
        return ""
    val = _read_attr(pattern, "Value", "CurrentValue")
    if val is None:
        return ""
    out = f"value={_fmt_num(val)}"
    lo = _read_attr(pattern, "Minimum", "CurrentMinimum")
    hi = _read_attr(pattern, "Maximum", "CurrentMaximum")
    if lo is not None and hi is not None:
        out += f" ({_fmt_num(lo)}-{_fmt_num(hi)})"
    return out


def _scroll_state(node) -> str:
    pattern = _get_pattern(node, "GetScrollPattern")
    if pattern is None:
        return ""
    val = _read_attr(pattern, "VerticalScrollPercent", "CurrentVerticalScrollPercent")
    if val is None:
        return ""
    try:
        pct = float(val)
    except (TypeError, ValueError):
        return ""
    if pct < 0:  # UIA "no scroll" sentinel (-1)
        return ""
    return f"v={round(pct)}%"


def _is_scrollable(node) -> bool:
    """True iff node exposes a ScrollPattern that is actually scrollable."""
    pattern = _get_pattern(node, "GetScrollPattern")
    if pattern is None:
        return False
    horiz = _read_attr(pattern, "HorizontallyScrollable")
    vert = _read_attr(pattern, "VerticallyScrollable")
    return bool(horiz) or bool(vert)


def _read_state(node, element_type: str, with_state: bool) -> str:
    """Return a short human-readable state string for ``node``, or "".

    No-op (``""``) when ``with_state`` is off, so the default 3-control path is
    byte-for-byte unchanged. Best-effort: any error degrades to "".
    """
    if not with_state:
        return ""
    try:
        if element_type == "checkbox":
            return _toggle_state(node)
        if element_type == "radio":
            return _selection_state(node)
        if element_type == "input":
            return _value_text(node)
        if element_type == "combobox":
            return _combo_state(node)
        if element_type == "slider":
            return _range_state(node)
        if element_type == "scrollbar":
            return _scroll_state(node)
    except Exception:  # noqa: BLE001 - state is best-effort, never break perception
        return ""
    return ""


def _iter_nodes(root):
    """Yield (node, depth) for a capped walk of the UIA subtree.

    Yields the live control node so the caller can read both its identity
    (``ControlTypeName`` / ``Name`` / ``BoundingRectangle``) and its pattern
    state. Depth/node count are capped to keep the per-screenshot cost low.
    """
    stack = [(root, 0)]
    seen = 0
    while stack and seen < _MAX_NODES:
        current, depth = stack.pop()
        seen += 1
        yield current, depth
        if depth < _MAX_DEPTH:
            try:
                children = current.GetChildren()
            except Exception:  # noqa: BLE001
                children = []
            for child in reversed(children):
                stack.append((child, depth + 1))


def _build_elements(root, scale, with_state, full_tree, scrollable, max_items):
    elements: List[UIElement] = []
    item_count = 0
    try:
        for node, _depth in _iter_nodes(root):
            try:
                control_type = node.ControlTypeName
                name = node.Name
                rect = node.BoundingRectangle
            except Exception:  # noqa: BLE001
                continue
            classified = _classify(control_type, name, with_state, full_tree)
            element_type = text = None
            state = ""
            if classified is not None:
                element_type, text = classified
                if element_type == "listitem":
                    if max_items <= 0 or item_count >= max_items:
                        continue
                    item_count += 1
                state = _read_state(node, element_type, with_state)
            elif scrollable and _is_scrollable(node):
                element_type = "scrollable"
                text = (name or "").strip()
                state = _scroll_state(node)
            else:
                continue
            bbox = _rect_to_bbox(rect, scale)
            if bbox is None:
                continue
            elements.append(
                UIElement(
                    type=element_type, bbox=bbox,
                    confidence=_UIA_CONFIDENCE, text=text, state=state,
                )
            )
    except Exception:  # noqa: BLE001 - never break a screenshot
        return elements
    return elements


def enumerate_window_controls(
    scale: Optional[float] = None,
    with_state: Optional[bool] = None,
    full_tree: Optional[bool] = None,
    scrollable: Optional[bool] = None,
    max_items: Optional[int] = None,
) -> List[UIElement]:
    """Enumerate native controls of the foreground window as UIElements.

    The default set is scrollbar / window-button / slider. When ``with_state``
    is on, also enumerate the discrete stateful controls (checkbox / radio /
    edit / combobox) and attach each control's UIA pattern state to the
    resulting :class:`UIElement` (``checked``, ``value="…"``, ``v=62%``, …).

    Best-effort and Windows-only: returns ``[]`` on any other platform, if
    ``uiautomation`` is unavailable, or on any traversal error.

    Args:
        scale: Physical/logical pixel ratio. Defaults to a freshly detected
            :class:`CoordinateScaler` scale. Injected by tests.
        with_state: Broaden enumeration to stateful controls and attach state.
            Defaults to ``settings.perception_uia_state``. Injected by tests.
        full_tree: Inject the full interactive UIA tree (buttons, hyperlinks,
            menu items, tab items, list/tree items). Defaults to
            ``settings.perception_uia_full_tree``.
        scrollable: Inject scrollable containers and their scroll position.
            Defaults to ``settings.perception_uia_scrollable``.
        max_items: Cap for list/tree items when ``full_tree`` is on.
            ``0`` means do not inject items. Defaults to
            ``settings.perception_uia_max_items``.
    """
    if sys.platform != "win32":
        return []
    try:
        import uiautomation  # noqa: F401 - lazy, Windows-only
    except Exception:  # noqa: BLE001 - package missing / import failure
        return []

    try:
        root = uiautomation.GetForegroundControl()
    except Exception:  # noqa: BLE001
        root = None
    if root is None:
        return []

    try:
        from agent_controller.config import settings
    except Exception:  # noqa: BLE001 - config unavailable; use safe defaults
        settings = None

    if scale is None:
        try:
            from agent_controller.action.scaling import CoordinateScaler

            if settings is not None and settings.action_per_monitor_dpi:
                hwnd = getattr(root, "NativeWindowHandle", 0) or 0
                scale = CoordinateScaler.for_window(hwnd).scale
            else:
                scale = CoordinateScaler.detect().scale
        except Exception:  # noqa: BLE001 - fall back to identity
            scale = 1.0

    if with_state is None:
        try:
            with_state = settings.perception_uia_state if settings is not None else False
        except Exception:  # noqa: BLE001 - fall back to off
            with_state = False

    if full_tree is None:
        full_tree = settings.perception_uia_full_tree if settings is not None else False
    if scrollable is None:
        scrollable = settings.perception_uia_scrollable if settings is not None else True
    if max_items is None:
        max_items = settings.perception_uia_max_items if settings is not None else 0

    return _build_elements(root, scale, with_state, full_tree, scrollable, max_items)
