"""ChatSession dispatch logic (pure, no real I/O / LLM / MCP)."""
from agent_controller.repl import ChatSession, DispatchResult


class FakeAgent:
    pass


def make_session(run_task=None):
    calls = []

    def default_rt(agent, task, *, reset, planning):
        calls.append({"task": task, "reset": reset, "planning": planning})
        return f"ran:{task}"

    session = ChatSession(FakeAgent(), run_task=run_task or default_rt)
    return session, calls


def test_empty_line_ignored():
    session, calls = make_session()
    result = session.dispatch("   ")
    assert result == DispatchResult(output="")
    assert calls == []


def test_exit_and_quit_set_should_exit():
    session, calls = make_session()
    assert session.dispatch("exit").should_exit is True
    assert session.dispatch("quit").should_exit is True
    assert calls == []


def test_reset_sets_flag_without_calling_run_task():
    session, calls = make_session()
    result = session.dispatch(":reset")
    assert result.should_exit is False
    assert "清空" in result.output
    assert calls == []
    assert session._reset_next is True


def test_context_and_compact_invoke_skills(monkeypatch):
    import agent_controller.repl as repl

    class FakeResult:
        success = True
        output = "SKILL-OUTPUT"

    class FakeSkill:
        def run(self, args):
            assert args == {}
            return FakeResult()

    monkeypatch.setattr(repl, "ContextSkill", FakeSkill)
    monkeypatch.setattr(repl, "CompactSkill", FakeSkill)
    session, calls = make_session()
    assert session.dispatch(":context").output == "SKILL-OUTPUT"
    assert session.dispatch(":compact").output == "SKILL-OUTPUT"
    assert calls == []
