from unittest.mock import MagicMock
import agent_controller.action.shell_ps as shell_ps


def test_system_tools_enabled_defaults_true():
    from agent_controller.config import settings
    assert settings.system_tools_enabled is True


def test_run_powershell_invokes_subprocess(monkeypatch):
    fake = MagicMock()
    fake.returncode = 0
    fake.stdout = "ok"
    fake.stderr = ""
    monkeypatch.setattr(shell_ps.subprocess, "run", lambda *a, **k: fake)
    rc, out, err = shell_ps.run_powershell("Get-Date")
    assert rc == 0 and out == "ok"


def test_run_powershell_handles_exception(monkeypatch):
    def boom(*a, **k):
        raise OSError("no shell")
    monkeypatch.setattr(shell_ps.subprocess, "run", boom)
    rc, out, err = shell_ps.run_powershell("x")
    assert rc != 0 and "no shell" in err
