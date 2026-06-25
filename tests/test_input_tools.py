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


def test_wait_for_text_hits_immediately(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    rep = MagicMock()
    rep.to_markup.return_value = "[btn_1] button \"保存\" at (1,2,3,4)"
    rep.window = None
    monkeypatch.setattr(tools, "get_screen_representation", lambda: rep)
    out = tools.WaitForTool().forward("text", "保存", timeout=2, interval=0.1)
    assert "found" in out and "保存" in out


def test_wait_for_text_times_out(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    rep = MagicMock()
    rep.to_markup.return_value = "[btn_1] button \"x\" at (1,2,3,4)"
    rep.window = None
    monkeypatch.setattr(tools, "get_screen_representation", lambda: rep)
    out = tools.WaitForTool().forward("text", "保存", timeout=0.3, interval=0.1)
    assert out.startswith("timeout:")


def test_wait_for_element_uses_ground_target(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    rep = MagicMock()
    rep.to_markup.return_value = ""
    rep.window = None
    monkeypatch.setattr(tools, "get_screen_representation", lambda: rep)
    monkeypatch.setattr(tools, "ground_target", lambda rep, t, window=None: (1, 1, None))
    out = tools.WaitForTool().forward("element", "btn_1", timeout=1, interval=0.1)
    assert "found" in out


def test_multi_select_clicks_each(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    monkeypatch.setattr(tools, "get_screen_representation", lambda: _fake_rep())
    coords = iter([(1, 1, None), (2, 2, None)])
    monkeypatch.setattr(tools, "ground_target", lambda rep, t, window=None: next(coords))
    out = tools.MultiSelectTool().forward(["a", "b"], press_ctrl=True)
    assert ex.click.call_count == 2
    assert "2" in out


def test_multi_edit_types_each(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    monkeypatch.setattr(tools, "get_screen_representation", lambda: _fake_rep())
    coords = iter([(1, 1, None), (2, 2, None)])
    monkeypatch.setattr(tools, "ground_target", lambda rep, t, window=None: next(coords))
    out = tools.MultiEditTool().forward([["in1", "hello"], ["in2", "world"]])
    assert ex.type_text.call_count == 2
    assert "2" in out


def test_multi_select_per_item_failure_does_not_abort(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    monkeypatch.setattr(tools, "get_screen_representation", lambda: _fake_rep())

    def _ground(rep, t, window=None):
        if t == "boom":
            raise RuntimeError("ground exploded")
        return (1, 1, None)

    monkeypatch.setattr(tools, "ground_target", _ground)
    out = tools.MultiSelectTool().forward(["ok1", "boom", "ok2"])
    assert ex.click.call_count == 2          # both good targets clicked
    assert "Selected 2 target(s)" in out
    assert "boom" in out                      # failure surfaced, not raised


def test_multi_edit_coerces_non_string_text(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    monkeypatch.setattr(tools, "get_screen_representation", lambda: _fake_rep())
    monkeypatch.setattr(tools, "ground_target", lambda rep, t, window=None: (1, 1, None))
    tools.MultiEditTool().forward([["in1", 123]])
    typed = ex.type_text.call_args[0][0]
    assert typed == "123"                      # int coerced to str


def test_shortcut_tool_empty_returns_error(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    out = tools.ShortcutTool().forward("+ +")
    assert "empty shortcut" in out
    ex.hotkey.assert_not_called()
