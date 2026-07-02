"""Tests for action/window.py own-window detection and hide/restore helper."""

from __future__ import annotations

import sys

import pytest

from agent_controller.action import window


def test_get_own_hwnd_non_windows_returns_none(monkeypatch):
    monkeypatch.setattr(window.sys, "platform", "linux")
    assert window.get_own_hwnd() is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only win32 APIs")
def test_hidden_own_window_restores_on_exception(monkeypatch):
    import win32con
    import win32gui

    calls = []

    def fake_show_window(hwnd, cmd):
        calls.append(cmd)
        return True

    # First IsWindowVisible (record initial state) True, then False (after hide).
    visible_returns = iter([True, False])

    def fake_is_visible(hwnd):
        try:
            return next(visible_returns)
        except StopIteration:
            return False

    monkeypatch.setattr(window, "get_own_hwnd", lambda: 12345)
    monkeypatch.setattr(win32gui, "ShowWindow", fake_show_window)
    monkeypatch.setattr(win32gui, "IsWindowVisible", fake_is_visible)

    with pytest.raises(RuntimeError):
        with window.hidden_own_window():
            # SW_HIDE should have been called before the body runs.
            assert win32con.SW_HIDE in calls
            raise RuntimeError("boom")

    # SW_SHOW must be called in finally to restore.
    assert win32con.SW_SHOW in calls
    # SW_HIDE was called before the raise.
    assert calls.index(win32con.SW_HIDE) < calls.index(win32con.SW_SHOW)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only win32 APIs")
def test_get_own_hwnd_returns_matching_hwnd(monkeypatch):
    import win32gui
    import win32process

    import os

    fake_pid = os.getpid()
    target_hwnd = 999

    class _FakeProc:
        pid = fake_pid

        def parents(self):
            return []

    import psutil

    monkeypatch.setattr(psutil, "Process", lambda: _FakeProc())

    def fake_enum(callback, ctx):
        # non-matching window then the matching one
        callback(111, ctx)
        callback(target_hwnd, ctx)

    def fake_is_visible(hwnd):
        return True

    def fake_get_pid(hwnd):
        # (thread_id, process_id)
        if hwnd == target_hwnd:
            return (0, fake_pid)
        return (0, 1)

    monkeypatch.setattr(win32gui, "EnumWindows", fake_enum)
    monkeypatch.setattr(win32gui, "IsWindowVisible", fake_is_visible)
    monkeypatch.setattr(win32gui, "GetConsoleWindow", lambda: 0, raising=False)
    monkeypatch.setattr(win32process, "GetWindowThreadProcessId", fake_get_pid)

    assert window.get_own_hwnd() == target_hwnd
