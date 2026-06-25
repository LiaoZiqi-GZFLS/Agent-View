from unittest.mock import MagicMock
import agent_controller.action.shell_ps as shell_ps


def test_system_tools_enabled_defaults_true():
    from agent_controller.config import settings
    assert settings.system_tools_enabled is True


import agent_controller.action.notification as notif


def test_notify_non_windows_returns_false(monkeypatch):
    monkeypatch.setattr(notif.sys, "platform", "linux")
    assert notif.notify("t", "m") is False


def test_notify_calls_powershell(monkeypatch):
    monkeypatch.setattr(notif.sys, "platform", "win32")
    seen = {}
    def _fake_run(cmd, timeout=30):
        seen["cmd"] = cmd
        return (0, "", "")
    monkeypatch.setattr(notif, "run_powershell", _fake_run)
    assert notif.notify("Hello", "World") is True
    assert "Hello" in seen["cmd"] and "World" in seen["cmd"]
