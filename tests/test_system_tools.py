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


import agent_controller.agent.tools as tools


def test_clipboard_get(monkeypatch):
    ex = MagicMock()
    ex.get_clipboard.return_value = "hi"
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    out = tools.ClipboardTool().forward(mode="get")
    assert "hi" in out


def test_clipboard_set(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    out = tools.ClipboardTool().forward(mode="set", text="x")
    ex.set_clipboard.assert_called_once_with("x")
    assert "set" in out.lower()


def test_registry_set_blocked_when_confirm_denies(monkeypatch):
    monkeypatch.setattr(tools, "require_confirm", lambda desc: False)
    called = {"v": False}
    monkeypatch.setattr(tools.registry, "reg_set",
                        lambda *a, **k: called.update(v=True) or True)
    out = tools.RegistryTool().forward(mode="set", path="HKCU:\\X", name="N", value="V")
    assert called["v"] is False
    assert "cancel" in out.lower()


def test_registry_get_no_confirm(monkeypatch):
    monkeypatch.setattr(tools.registry, "reg_get", lambda p, n: "the-value")
    out = tools.RegistryTool().forward(mode="get", path="HKCU:\\X", name="N")
    assert "the-value" in out
