from unittest.mock import MagicMock
import agent_controller.action.shell_ps as shell_ps


def test_system_tools_enabled_defaults_true():
    from agent_controller.config import settings
    assert settings.system_tools_enabled is True


import agent_controller.action.notification as notif


def test_notify_non_windows_returns_false(monkeypatch):
    monkeypatch.setattr(notif.sys, "platform", "linux")
    assert notif.notify("t", "m") is False


import agent_controller.action.registry as reg


def test_reg_get_builds_get_itemproperty(monkeypatch):
    seen = {}
    def _fake_run(cmd, timeout=30):
        seen["cmd"] = cmd
        return (0, "value-x", "")
    monkeypatch.setattr(reg, "run_powershell", _fake_run)
    out = reg.reg_get("HKCU:\\Software\\X", "Name")
    assert "Get-ItemProperty" in seen["cmd"]
    assert "value-x" in out


def test_reg_set_builds_set_itemproperty(monkeypatch):
    seen = {}
    def _fake_run(cmd, timeout=30):
        seen["cmd"] = cmd
        return (0, "", "")
    monkeypatch.setattr(reg, "run_powershell", _fake_run)
    ok = reg.reg_set("HKCU:\\Software\\X", "Name", "val", "String")
    assert ok is True
    assert "Set-ItemProperty" in seen["cmd"]


def test_reg_delete_builds_remove(monkeypatch):
    seen = {}
    def _fake_run(cmd, timeout=30):
        seen["cmd"] = cmd
        return (0, "", "")
    monkeypatch.setattr(reg, "run_powershell", _fake_run)
    assert reg.reg_delete("HKCU:\\Software\\X", "Name") is True
    assert "Remove-ItemProperty" in seen["cmd"]
