"""Tests for UIA pattern-based actions."""
import sys
from unittest.mock import MagicMock, patch

import pytest

from agent_controller.action.uia_actions import (
    _find_uia_element,
    _lazy_import_uiautomation,
    try_uia_action,
    uia_click,
    uia_expand,
    uia_invoke,
    uia_range_set_value,
    uia_select,
    uia_set_value,
    uia_toggle,
)
from agent_controller.perception.detector import UIElement


class _Rect:
    def __init__(self, left, top, right, bottom):
        self.left, self.top, self.right, self.bottom = left, top, right, bottom


def _make_node(control_type, name, rect, **patterns):
    node = MagicMock()
    node.ControlTypeName = control_type
    node.Name = name
    node.BoundingRectangle = rect
    for getter, pattern in patterns.items():
        setattr(node, getter, lambda p=pattern: p)
    node.GetChildren.return_value = []
    return node


# --- lazy import -----------------------------------------------------------


def test_lazy_import_returns_none_on_non_windows():
    with patch.object(sys, "platform", "linux"):
        assert _lazy_import_uiautomation() is None


def test_lazy_import_returns_none_on_import_failure():
    with patch.object(sys, "platform", "win32"), patch(
        "builtins.__import__", side_effect=ImportError("no module")
    ):
        assert _lazy_import_uiautomation() is None


# --- element finder --------------------------------------------------------


def test_find_uia_element_matches_by_type_text_and_bbox():
    ok = _make_node("ButtonControl", "OK", _Rect(10, 20, 30, 40))
    root = _make_node("WindowControl", "App", _Rect(0, 0, 100, 100))
    root.GetChildren.return_value = [ok]
    fake_uia = MagicMock()
    fake_uia.GetForegroundControl.return_value = root

    element = UIElement(type="button", bbox=(10, 20, 20, 20), confidence=1.0, text="OK")
    found = _find_uia_element(fake_uia, element, scale=1.0)
    assert found is ok


def test_find_uia_element_returns_none_when_type_differs():
    text = _make_node("TextControl", "OK", _Rect(10, 20, 30, 40))
    root = _make_node("WindowControl", "App", _Rect(0, 0, 100, 100))
    root.GetChildren.return_value = [text]
    fake_uia = MagicMock()
    fake_uia.GetForegroundControl.return_value = root

    element = UIElement(type="button", bbox=(10, 20, 20, 20), confidence=1.0, text="OK")
    assert _find_uia_element(fake_uia, element, scale=1.0) is None


def test_find_uia_element_returns_none_when_text_mismatches():
    btn = _make_node("ButtonControl", "Cancel", _Rect(10, 20, 30, 40))
    root = _make_node("WindowControl", "App", _Rect(0, 0, 100, 100))
    root.GetChildren.return_value = [btn]
    fake_uia = MagicMock()
    fake_uia.GetForegroundControl.return_value = root

    element = UIElement(type="button", bbox=(10, 20, 20, 20), confidence=1.0, text="OK")
    assert _find_uia_element(fake_uia, element, scale=1.0) is None


def test_find_uia_element_window_button_allows_suffixed_name():
    btn = _make_node("ButtonControl", "Close Notepad", _Rect(380, 0, 400, 20))
    root = _make_node("WindowControl", "App", _Rect(0, 0, 400, 600))
    root.GetChildren.return_value = [btn]
    fake_uia = MagicMock()
    fake_uia.GetForegroundControl.return_value = root

    element = UIElement(
        type="window_button", bbox=(380, 0, 20, 20), confidence=1.0, text="Close"
    )
    found = _find_uia_element(fake_uia, element, scale=1.0)
    assert found is btn


# --- pattern primitives ----------------------------------------------------


def test_uia_invoke_calls_invoke():
    pattern = MagicMock()
    node = MagicMock()
    node.GetInvokePattern.return_value = pattern
    assert uia_invoke(node) is True
    pattern.Invoke.assert_called_once()


def test_uia_invoke_returns_false_when_no_pattern():
    node = MagicMock()
    node.GetInvokePattern.return_value = None
    assert uia_invoke(node) is False


def test_uia_toggle_calls_toggle():
    pattern = MagicMock()
    node = MagicMock()
    node.GetTogglePattern.return_value = pattern
    assert uia_toggle(node) is True
    pattern.Toggle.assert_called_once()


def test_uia_select_calls_select():
    pattern = MagicMock()
    node = MagicMock()
    node.GetSelectionItemPattern.return_value = pattern
    assert uia_select(node) is True
    pattern.Select.assert_called_once()


def test_uia_set_value_calls_set_value():
    pattern = MagicMock()
    node = MagicMock()
    node.GetValuePattern.return_value = pattern
    assert uia_set_value(node, "hello") is True
    pattern.SetValue.assert_called_once_with("hello")


def test_uia_expand_calls_expand_when_collapsed():
    pattern = MagicMock()
    pattern.ExpandCollapseState = 0  # collapsed
    node = MagicMock()
    node.GetExpandCollapsePattern.return_value = pattern
    assert uia_expand(node, expand=True) is True
    pattern.Expand.assert_called_once()


def test_uia_expand_calls_collapse_when_expanded():
    pattern = MagicMock()
    pattern.ExpandCollapseState = 1  # expanded
    node = MagicMock()
    node.GetExpandCollapsePattern.return_value = pattern
    assert uia_expand(node, expand=False) is True
    pattern.Collapse.assert_called_once()


def test_uia_range_set_value_calls_set_value():
    pattern = MagicMock()
    node = MagicMock()
    node.GetRangeValuePattern.return_value = pattern
    assert uia_range_set_value(node, 42.0) is True
    pattern.SetValue.assert_called_once_with(42.0)


# --- dispatcher ------------------------------------------------------------


def test_try_uia_action_click_uses_invoke():
    pattern = MagicMock()
    btn = _make_node("ButtonControl", "OK", _Rect(10, 20, 30, 40), GetInvokePattern=pattern)
    root = _make_node("WindowControl", "App", _Rect(0, 0, 100, 100))
    root.GetChildren.return_value = [btn]
    fake_uia = MagicMock()
    fake_uia.GetForegroundControl.return_value = root

    element = UIElement(type="button", bbox=(10, 20, 20, 20), confidence=1.0, text="OK")
    with patch("agent_controller.action.uia_actions._lazy_import_uiautomation", return_value=fake_uia):
        assert try_uia_action(element, "click") is True
    pattern.Invoke.assert_called_once()


def test_try_uia_action_click_checkbox_uses_toggle_when_no_invoke():
    toggle_pattern = MagicMock()
    chk = _make_node(
        "CheckBoxControl", "记住我", _Rect(10, 20, 30, 40), GetInvokePattern=None, GetTogglePattern=toggle_pattern
    )
    root = _make_node("WindowControl", "App", _Rect(0, 0, 100, 100))
    root.GetChildren.return_value = [chk]
    fake_uia = MagicMock()
    fake_uia.GetForegroundControl.return_value = root

    element = UIElement(
        type="checkbox", bbox=(10, 20, 20, 20), confidence=1.0, text="记住我"
    )
    with patch("agent_controller.action.uia_actions._lazy_import_uiautomation", return_value=fake_uia):
        assert try_uia_action(element, "click") is True
    toggle_pattern.Toggle.assert_called_once()


def test_try_uia_action_set_value_uses_value_pattern():
    value_pattern = MagicMock()
    edit = _make_node(
        "EditControl", "搜索", _Rect(10, 20, 110, 40), GetValuePattern=value_pattern
    )
    root = _make_node("WindowControl", "App", _Rect(0, 0, 200, 100))
    root.GetChildren.return_value = [edit]
    fake_uia = MagicMock()
    fake_uia.GetForegroundControl.return_value = root

    element = UIElement(type="input", bbox=(10, 20, 100, 20), confidence=1.0, text="搜索")
    with patch("agent_controller.action.uia_actions._lazy_import_uiautomation", return_value=fake_uia):
        assert try_uia_action(element, "set_value", value="hello") is True
    value_pattern.SetValue.assert_called_once_with("hello")


def test_try_uia_action_returns_false_when_element_not_found():
    root = _make_node("WindowControl", "App", _Rect(0, 0, 100, 100))
    fake_uia = MagicMock()
    fake_uia.GetForegroundControl.return_value = root

    element = UIElement(type="button", bbox=(10, 20, 20, 20), confidence=1.0, text="OK")
    with patch("agent_controller.action.uia_actions._lazy_import_uiautomation", return_value=fake_uia):
        assert try_uia_action(element, "click") is False


def test_try_uia_action_returns_false_on_non_windows():
    element = UIElement(type="button", bbox=(10, 20, 20, 20), confidence=1.0, text="OK")
    with patch.object(sys, "platform", "linux"):
        assert try_uia_action(element, "click") is False
