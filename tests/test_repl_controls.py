"""Pure chat-control kernel: key mapping, control-flow, step formatting."""
import pytest

from agent_controller.repl_controls import (
    PauseAction,
    ChatAbort,
    decide_pause_action,
    apply_pause_action,
    format_step,
)


@pytest.mark.parametrize("char,expected", [
    ("\x1b", PauseAction.RESUME),   # Esc
    ("a", PauseAction.ABORT),
    ("A", PauseAction.ABORT),
    ("\r", PauseAction.ABORT),      # Enter (CR)
    ("\n", PauseAction.ABORT),      # Enter (LF)
    ("\x03", PauseAction.QUIT),     # Ctrl-C raw byte
    ("z", None),
    ("", None),
])
def test_decide_pause_action(char, expected):
    assert decide_pause_action(char) is expected


def test_apply_resume_returns_none():
    assert apply_pause_action(PauseAction.RESUME) is None


def test_apply_abort_raises_chatabort():
    with pytest.raises(ChatAbort):
        apply_pause_action(PauseAction.ABORT)


def test_apply_quit_raises_keyboardinterrupt():
    with pytest.raises(KeyboardInterrupt):
        apply_pause_action(PauseAction.QUIT)


class _Call:
    def __init__(self, name, arguments=None):
        self.name = name
        self.arguments = arguments


class _Step:
    def __init__(self, step_number=None, tool_calls=None, code_action=None):
        self.step_number = step_number
        self.tool_calls = tool_calls
        self.code_action = code_action


def test_format_step_prefers_code_action_first_line():
    step = _Step(step_number=2, code_action="click('btn_1')\nmore_code()")
    assert format_step(step) == "Step 2 · click('btn_1')"


def test_format_step_skips_comment_lines():
    step = _Step(step_number=3, code_action="# think first\ntype('hi')")
    assert format_step(step) == "Step 3 · type('hi')"


def test_format_step_falls_back_to_tool_calls():
    step = _Step(step_number=4, tool_calls=[_Call("screenshot")])
    assert format_step(step) == "Step 4 · screenshot"


def test_format_step_truncates_long_line():
    long = "x" * 200
    step = _Step(step_number=1, code_action=long)
    out = format_step(step)
    assert out.startswith("Step 1 · ")
    assert out.endswith("…")
    assert len(out) < 120


def test_format_step_bare_object_never_raises():
    assert format_step(object()) == "Step"


def test_format_step_no_number_no_action():
    assert format_step(_Step()) == "Step"
