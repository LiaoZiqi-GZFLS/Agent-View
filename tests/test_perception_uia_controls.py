"""Tests for UIA-augmented control enumeration.

The pure helpers are tested directly; ``enumerate_window_controls`` is tested
via a fake ``uiautomation`` module so it runs on any platform.
"""
import sys
import types

import pytest

from agent_controller.perception import uia_controls
from agent_controller.perception.uia_controls import (
    _classify,
    _normalize_window_button,
    _rect_to_bbox,
    _read_state,
    enumerate_window_controls,
)


# --- _normalize_window_button ----------------------------------------------

def test_normalize_window_button_english():
    assert _normalize_window_button("Close") == "Close"
    assert _normalize_window_button("Minimize") == "Minimize"
    assert _normalize_window_button("Maximize") == "Maximize"
    assert _normalize_window_button("Restore") == "Restore"


def test_normalize_window_button_localized():
    assert _normalize_window_button("最小化") == "Minimize"
    assert _normalize_window_button("最大化") == "Maximize"
    assert _normalize_window_button("关闭") == "Close"
    assert _normalize_window_button("向下还原") == "Restore"


def test_normalize_window_button_leading_token():
    assert _normalize_window_button("Close Notepad") == "Close"


def test_normalize_window_button_non_button_returns_none():
    assert _normalize_window_button("") is None
    assert _normalize_window_button("Some Other Control") is None


# --- _rect_to_bbox ----------------------------------------------------------

class _Rect:
    def __init__(self, left, top, right, bottom):
        self.left, self.top, self.right, self.bottom = left, top, right, bottom


def test_rect_to_bbox_object_scaled():
    bbox = _rect_to_bbox(_Rect(10, 20, 30, 50), scale=2.0)
    assert bbox == (20, 40, 40, 60)  # (l,t scaled), (w=20,h=30 scaled)


def test_rect_to_bbox_tuple_identity_scale():
    bbox = _rect_to_bbox((10, 20, 60, 120), scale=1.0)
    assert bbox == (10, 20, 50, 100)


def test_rect_to_bbox_degenerate_returns_none():
    assert _rect_to_bbox(_Rect(10, 10, 10, 50), scale=1.0) is None  # zero width
    assert _rect_to_bbox(_Rect(10, 10, 50, 10), scale=1.0) is None  # zero height


# --- _classify --------------------------------------------------------------
# uiautomation reports control types with a trailing "Control"
# (ScrollBarControl / ButtonControl / SliderControl), so the classifier must
# tolerate that suffix — this is what the real File Explorer tree produces.

def test_classify_scrollbar():
    assert _classify("ScrollBarControl", "垂直滚动条") == ("scrollbar", "垂直滚动条")
    # bare name (no suffix) also accepted
    assert _classify("ScrollBar", "Vertical") == ("scrollbar", "Vertical")


def test_classify_slider():
    assert _classify("SliderControl", "Volume") == ("slider", "Volume")


def test_classify_window_button():
    assert _classify("ButtonControl", "Close") == ("window_button", "Close")
    assert _classify("ButtonControl", "最大化") == ("window_button", "Maximize")
    assert _classify("ButtonControl", "最小化") == ("window_button", "Minimize")


def test_classify_plain_button_skipped():
    assert _classify("ButtonControl", "Submit") is None


def test_classify_close_tab_button_not_window_button():
    # Regression: "关闭标签页" (close-tab) merely starts with "关闭" — it must
    # NOT be misread as the window Close button.
    assert _classify("ButtonControl", "关闭标签页") is None


def test_classify_split_button_skipped():
    # "SplitButtonControl" strips to "SplitButton", not "Button" -> skipped.
    assert _classify("SplitButtonControl", "主文件夹") is None


def test_classify_other_control_skipped():
    assert _classify("TextControl", "hello") is None


# --- _classify with_state (stateful controls, gated) ------------------------

def test_classify_stateful_controls_with_state():
    assert _classify("CheckBoxControl", "记住我", with_state=True) == ("checkbox", "记住我")
    assert _classify("RadioButtonControl", "选项A", with_state=True) == ("radio", "选项A")
    assert _classify("EditControl", "搜索", with_state=True) == ("input", "搜索")
    assert _classify("ComboBoxControl", "排序方式", with_state=True) == ("combobox", "排序方式")


def test_classify_stateful_controls_skipped_without_state():
    # Gating: default (with_state=False) keeps today's lean 3-control set.
    assert _classify("CheckBoxControl", "记住我") is None
    assert _classify("RadioButtonControl", "选项A") is None
    assert _classify("EditControl", "搜索") is None
    assert _classify("ComboBoxControl", "排序方式") is None


# --- _read_state ------------------------------------------------------------

class _Pattern:
    """A fake UIA pattern object exposing arbitrary attributes."""

    def __init__(self, **attrs):
        for k, v in attrs.items():
            setattr(self, k, v)


def _node_with_pattern(getter_name, pattern):
    node = _FakeNode("X", "", (0, 0, 10, 10))
    setattr(node, getter_name, lambda: pattern)
    return node


def test_read_state_checkbox_toggle():
    on = _node_with_pattern("GetTogglePattern", _Pattern(ToggleState=1))
    off = _node_with_pattern("GetTogglePattern", _Pattern(ToggleState=0))
    ind = _node_with_pattern("GetTogglePattern", _Pattern(ToggleState=2))
    assert _read_state(on, "checkbox", True) == "checked"
    assert _read_state(off, "checkbox", True) == "unchecked"
    assert _read_state(ind, "checkbox", True) == "indeterminate"


def test_read_state_radio_selection():
    sel = _node_with_pattern("GetSelectionItemPattern", _Pattern(IsSelected=True))
    uns = _node_with_pattern("GetSelectionItemPattern", _Pattern(IsSelected=False))
    assert _read_state(sel, "radio", True) == "selected"
    assert _read_state(uns, "radio", True) == "unselected"


def test_read_state_input_value():
    node = _node_with_pattern("GetValuePattern", _Pattern(Value="hello"))
    assert _read_state(node, "input", True) == 'value="hello"'
    empty = _node_with_pattern("GetValuePattern", _Pattern(Value=""))
    assert _read_state(empty, "input", True) == ""


def test_read_state_input_value_truncated():
    node = _node_with_pattern("GetValuePattern", _Pattern(Value="x" * 200))
    state = _read_state(node, "input", True)
    assert state.startswith('value="' + "x" * 60)
    assert state.endswith('…"')


def test_read_state_input_value_via_method():
    # ValuePattern.CurrentValue() (method form) instead of .Value property.
    node = _node_with_pattern("GetValuePattern", _Pattern(CurrentValue=lambda: "world"))
    assert _read_state(node, "input", True) == 'value="world"'


def test_read_state_combobox_value_and_expand():
    pattern_node = _FakeNode("ComboBoxControl", "排序", (0, 0, 10, 10))
    pattern_node.GetValuePattern = lambda: _Pattern(Value="名称")
    pattern_node.GetExpandCollapsePattern = lambda: _Pattern(ExpandCollapseState=0)
    assert _read_state(pattern_node, "combobox", True) == 'value="名称"; collapsed'


def test_read_state_slider_range():
    node = _node_with_pattern(
        "GetRangeValuePattern", _Pattern(Value=30, Minimum=0, Maximum=100)
    )
    assert _read_state(node, "slider", True) == "value=30 (0-100)"


def test_read_state_scrollbar_percent():
    node = _node_with_pattern(
        "GetScrollPattern", _Pattern(VerticalScrollPercent=62.4)
    )
    assert _read_state(node, "scrollbar", True) == "v=62%"
    # -1 is the UIA "no scroll" sentinel -> no state.
    none = _node_with_pattern("GetScrollPattern", _Pattern(VerticalScrollPercent=-1))
    assert _read_state(none, "scrollbar", True) == ""


def test_read_state_off_when_disabled():
    node = _node_with_pattern("GetTogglePattern", _Pattern(ToggleState=1))
    assert _read_state(node, "checkbox", False) == ""


def test_read_state_missing_pattern_is_empty():
    # A node lacking the getter degrades to "" (best-effort).
    bare = _FakeNode("CheckBoxControl", "x", (0, 0, 10, 10))
    assert _read_state(bare, "checkbox", True) == ""



def test_normalize_window_button_trailing_label_needs_space():
    # "Close Notepad" -> Close (space boundary); no false-positive without it.
    assert _normalize_window_button("Close Notepad") == "Close"


# --- enumerate_window_controls ---------------------------------------------

def test_enumerate_returns_empty_off_windows(monkeypatch):
    monkeypatch.setattr(uia_controls.sys, "platform", "linux")
    assert enumerate_window_controls() == []


class _FakeNode:
    def __init__(self, control_type, name, rect, children=None, hwnd=0):
        self.ControlTypeName = control_type
        self.Name = name
        self.BoundingRectangle = rect
        self._children = children or []
        self.NativeWindowHandle = hwnd

    def GetChildren(self):
        return self._children


def _install_fake_uiautomation(monkeypatch, root):
    fake = types.ModuleType("uiautomation")
    fake.GetForegroundControl = lambda: root
    monkeypatch.setitem(sys.modules, "uiautomation", fake)
    monkeypatch.setattr(uia_controls.sys, "platform", "win32")


def test_enumerate_maps_controls(monkeypatch):
    scrollbar = _FakeNode("ScrollBarControl", "Vertical", (0, 0, 20, 200))
    close_btn = _FakeNode("ButtonControl", "Close", (380, 0, 400, 20))
    plain_btn = _FakeNode("ButtonControl", "Submit", (10, 300, 80, 320))
    root = _FakeNode("WindowControl", "App", (0, 0, 400, 600),
                     children=[scrollbar, close_btn, plain_btn])
    _install_fake_uiautomation(monkeypatch, root)

    elements = enumerate_window_controls(scale=1.0)
    types_seen = {(e.type, e.text) for e in elements}
    assert ("scrollbar", "Vertical") in types_seen
    assert ("window_button", "Close") in types_seen
    # Plain button is not a window button -> skipped
    assert all(e.text != "Submit" for e in elements)
    # All UIA elements carry the high confidence used to win dedup ties.
    assert all(e.confidence == uia_controls._UIA_CONFIDENCE for e in elements)


def test_enumerate_applies_scale(monkeypatch):
    scrollbar = _FakeNode("ScrollBarControl", "V", (10, 20, 30, 220))
    root = _FakeNode("WindowControl", "App", (0, 0, 400, 600), children=[scrollbar])
    _install_fake_uiautomation(monkeypatch, root)

    elements = enumerate_window_controls(scale=2.0)
    sb = next(e for e in elements if e.type == "scrollbar")
    assert sb.bbox == (20, 40, 40, 400)  # rect * 2


def test_enumerate_empty_when_no_foreground(monkeypatch):
    fake = types.ModuleType("uiautomation")
    fake.GetForegroundControl = lambda: None
    monkeypatch.setitem(sys.modules, "uiautomation", fake)
    monkeypatch.setattr(uia_controls.sys, "platform", "win32")
    assert enumerate_window_controls(scale=1.0) == []


from agent_controller.config import settings as real_settings


def test_enumerate_uses_per_window_scale_when_configured(monkeypatch):
    scrollbar = _FakeNode("ScrollBarControl", "V", (10, 20, 30, 220), hwnd=42)
    root = _FakeNode("WindowControl", "App", (0, 0, 400, 600), children=[scrollbar], hwnd=42)
    _install_fake_uiautomation(monkeypatch, root)
    monkeypatch.setattr(real_settings, "action_per_monitor_dpi", True)

    import agent_controller.action.scaling as scaling

    original = scaling._scale_for_window
    calls = []

    def fake_scale_for_window(hwnd):
        calls.append(hwnd)
        return 2.0

    monkeypatch.setattr(scaling, "_scale_for_window", fake_scale_for_window)

    elements = enumerate_window_controls()
    sb = next(e for e in elements if e.type == "scrollbar")
    assert sb.bbox == (20, 40, 40, 400)
    assert calls == [42]

    monkeypatch.setattr(scaling, "_scale_for_window", original)


def test_enumerate_with_state_attaches_state(monkeypatch):
    checkbox = _FakeNode("CheckBoxControl", "记住我", (10, 10, 30, 30))
    checkbox.GetTogglePattern = lambda: _Pattern(ToggleState=0)
    root = _FakeNode("WindowControl", "App", (0, 0, 400, 600), children=[checkbox])
    _install_fake_uiautomation(monkeypatch, root)

    elements = enumerate_window_controls(scale=1.0, with_state=True)
    chk = next(e for e in elements if e.type == "checkbox")
    assert chk.text == "记住我"
    assert chk.state == "unchecked"


def test_enumerate_without_state_skips_stateful_controls(monkeypatch):
    checkbox = _FakeNode("CheckBoxControl", "记住我", (10, 10, 30, 30))
    checkbox.GetTogglePattern = lambda: _Pattern(ToggleState=0)
    root = _FakeNode("WindowControl", "App", (0, 0, 400, 600), children=[checkbox])
    _install_fake_uiautomation(monkeypatch, root)

    # with_state off: checkbox is not a default-set control, so not emitted.
    elements = enumerate_window_controls(scale=1.0, with_state=False)
    assert all(e.type != "checkbox" for e in elements)


def test_uia_perception_settings_defaults():
    from agent_controller.config import settings
    assert settings.perception_uia_full_tree is False
    assert settings.perception_uia_scrollable is True
    assert settings.perception_uia_max_items == 0


from agent_controller.perception import uia_controls as uc


def test_classify_full_tree_includes_hyperlink_and_menuitem():
    assert uc._classify("HyperlinkControl", "登录", full_tree=True) == ("button", "登录")
    assert uc._classify("MenuItemControl", "文件", full_tree=True) == ("button", "文件")
    assert uc._classify("TabItemControl", "常规", full_tree=True) == ("button", "常规")


def test_classify_items_marked_as_listitem_type():
    assert uc._classify("ListItemControl", "行1", full_tree=True) == ("listitem", "行1")
    assert uc._classify("TreeItemControl", "节点", full_tree=True) == ("listitem", "节点")


def test_classify_full_tree_off_keeps_lean_behavior():
    assert uc._classify("HyperlinkControl", "x", full_tree=False) is None


class _FakeScrollPattern:
    HorizontallyScrollable = False
    VerticallyScrollable = True
    HorizontalScrollPercent = -1
    VerticalScrollPercent = 62.0


class _FakeScrollNode:
    ControlTypeName = "PaneControl"
    Name = "内容区"

    def GetScrollPattern(self):
        return _FakeScrollPattern()


def test_is_scrollable_detects_vertical():
    node = _FakeScrollNode()
    assert uc._is_scrollable(node) is True


def test_is_scrollable_false_when_no_pattern():
    class N:
        def GetScrollPattern(self):
            return None
    assert uc._is_scrollable(N()) is False


def test_enumerate_full_tree_caps_items(monkeypatch):
    class _N:
        def __init__(self, ct, name):
            self.ControlTypeName = ct
            self.Name = name
            self.BoundingRectangle = type("R", (), {
                "left": 0, "top": 0, "right": 10, "bottom": 10})()
            self.NativeWindowHandle = 0
        def GetChildren(self):
            return []
    nodes = [
        _N("ButtonControl", "OK"),
        _N("ListItemControl", "a"),
        _N("ListItemControl", "b"),
        _N("ListItemControl", "c"),
    ]
    monkeypatch.setattr(uc.sys, "platform", "win32")
    monkeypatch.setattr(uc, "_iter_nodes", lambda root: [(n, 0) for n in nodes])
    monkeypatch.setattr(uc, "_rect_to_bbox", lambda rect, scale: (0, 0, 10, 10))
    out = uc._build_elements(
        root=object(), scale=1.0, with_state=False,
        full_tree=True, scrollable=False, max_items=1,
    )
    types = [e.type for e in out]
    assert types.count("button") == 1
    assert types.count("listitem") == 1

