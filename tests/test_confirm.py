from agent_controller.config import settings
from agent_controller.agent import confirm as confirm_mod
from agent_controller.agent.confirm import require_confirm, set_confirmer


def test_dangerous_tools_confirm_defaults_true():
    assert settings.dangerous_tools_confirm is True


def test_require_confirm_allows_when_setting_off(monkeypatch):
    monkeypatch.setattr(confirm_mod.settings, "dangerous_tools_confirm", False)
    token = set_confirmer(lambda desc: False)
    try:
        assert require_confirm("rm -rf /tmp/x") is True
    finally:
        confirm_mod._confirmer.reset(token)


def test_require_confirm_routes_to_confirmer_when_on(monkeypatch):
    monkeypatch.setattr(confirm_mod.settings, "dangerous_tools_confirm", True)
    seen = {}

    def fake(desc):
        seen["desc"] = desc
        return True

    token = set_confirmer(fake)
    try:
        assert require_confirm("delete C:/x") is True
        assert seen["desc"] == "delete C:/x"
    finally:
        confirm_mod._confirmer.reset(token)


def test_require_confirm_denies_when_confirmer_denies(monkeypatch):
    monkeypatch.setattr(confirm_mod.settings, "dangerous_tools_confirm", True)
    token = set_confirmer(lambda desc: False)
    try:
        assert require_confirm("kill pid 999") is False
    finally:
        confirm_mod._confirmer.reset(token)


def test_default_confirmer_denies_when_not_a_tty(monkeypatch):
    monkeypatch.setattr(confirm_mod.sys.stdin, "isatty", lambda: False)
    assert confirm_mod.default_confirmer("anything") is False


def test_cli_imports_and_installs_confirmer():
    import importlib
    from agent_controller import cli  # noqa: F401
    importlib.reload(cli)
    assert confirm_mod._confirmer.get() is not None
