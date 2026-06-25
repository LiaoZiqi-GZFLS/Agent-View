def test_input_tools_enabled_defaults_true():
    from agent_controller.config import settings
    assert settings.input_tools_enabled is True


from unittest.mock import MagicMock
import agent_controller.agent.tools as tools


def _fake_rep():
    rep = MagicMock()
    rep.window = None
    return rep


def test_move_tool_resolves_and_moves(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    monkeypatch.setattr(tools, "get_screen_representation", lambda: _fake_rep())
    monkeypatch.setattr(tools, "ground_target", lambda rep, t, window=None: (40, 50, None))
    out = tools.MoveTool().forward("btn_1")
    ex.move_to.assert_called_once_with(40, 50)
    assert "40" in out and "50" in out


def test_move_tool_unresolved_returns_error(monkeypatch):
    monkeypatch.setattr(tools, "get_screen_representation", lambda: _fake_rep())
    monkeypatch.setattr(tools, "ground_target", lambda rep, t, window=None: None)
    out = tools.MoveTool().forward("nope")
    assert "could not resolve" in out


def test_shortcut_tool_splits_keys(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    out = tools.ShortcutTool().forward("ctrl+c")
    ex.hotkey.assert_called_once_with(["ctrl", "c"])
    assert "ctrl+c" in out


def test_wait_tool_sleeps(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    out = tools.WaitTool().forward(1.5)
    ex.wait.assert_called_once_with(1.5)
    assert "1.5" in out
