def test_window_tools_enabled_defaults_true():
    from agent_controller.config import settings
    assert settings.window_tools_enabled is True


from unittest.mock import MagicMock
import agent_controller.action.process as proc


def test_list_processes_returns_dicts(monkeypatch):
    p1 = MagicMock()
    p1.info = {"pid": 10, "name": "a.exe", "cpu_percent": 1.0, "memory_percent": 2.0}
    p2 = MagicMock()
    p2.info = {"pid": 11, "name": "b.exe", "cpu_percent": 3.0, "memory_percent": 4.0}
    monkeypatch.setattr(proc.psutil, "process_iter", lambda attrs: [p1, p2])
    out = proc.list_processes()
    assert {"pid": 10, "name": "a.exe", "cpu_percent": 1.0, "memory_percent": 2.0} in out


def test_kill_process_by_pid(monkeypatch):
    killed = {}
    fake = MagicMock()
    fake.terminate = lambda: killed.setdefault("done", True)
    monkeypatch.setattr(proc.psutil, "Process", lambda pid: fake)
    assert proc.kill_process(pid=123) is True
    assert killed["done"] is True


def test_kill_process_by_name(monkeypatch):
    p = MagicMock()
    p.info = {"pid": 5, "name": "target.exe"}
    p.terminate = MagicMock()
    monkeypatch.setattr(proc.psutil, "process_iter", lambda attrs: [p])
    assert proc.kill_process(name="target.exe") is True
    p.terminate.assert_called_once()


import sys
import pytest
import agent_controller.action.window as win


def test_list_windows_non_windows_returns_empty(monkeypatch):
    monkeypatch.setattr(win.sys, "platform", "linux")
    assert win.list_windows() == []


def test_focus_window_non_windows_returns_false(monkeypatch):
    monkeypatch.setattr(win.sys, "platform", "linux")
    assert win.focus_window("Notepad") is False


@pytest.mark.skipif(sys.platform != "win32", reason="win32 only")
def test_list_windows_returns_tuples_on_windows():
    out = win.list_windows()
    assert isinstance(out, list)
    if out:
        assert isinstance(out[0][0], int) and isinstance(out[0][1], str)
