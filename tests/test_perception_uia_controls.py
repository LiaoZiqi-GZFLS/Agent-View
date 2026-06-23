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


def test_normalize_window_button_trailing_label_needs_space():
    # "Close Notepad" -> Close (space boundary); no false-positive without it.
    assert _normalize_window_button("Close Notepad") == "Close"


# --- enumerate_window_controls ---------------------------------------------

def test_enumerate_returns_empty_off_windows(monkeypatch):
    monkeypatch.setattr(uia_controls.sys, "platform", "linux")
    assert enumerate_window_controls() == []


class _FakeNode:
    def __init__(self, control_type, name, rect, children=None):
        self.ControlTypeName = control_type
        self.Name = name
        self.BoundingRectangle = rect
        self._children = children or []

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
