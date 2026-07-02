"""ChatSession dispatch logic (pure, no real I/O / LLM / MCP)."""
from agent_controller.repl import ChatSession, DispatchResult


class FakeAgent:
    pass


def make_session(run_task=None):
    calls = []

    def default_rt(agent, task, *, reset, planning, on_step=None):
        calls.append({"task": task, "reset": reset, "planning": planning, "on_step": on_step})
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


def test_skill_exception_does_not_kill_session(monkeypatch):
    import agent_controller.repl as repl

    class BoomSkill:
        def run(self, args):
            raise RuntimeError("skill-kaboom")

    monkeypatch.setattr(repl, "ContextSkill", BoomSkill)
    session, calls = make_session()
    result = session.dispatch(":context")
    assert result.should_exit is False
    assert "skill-kaboom" in result.output
    assert calls == []


def test_fresh_mode_resets_every_turn():
    session, calls = make_session()
    session._fresh = True  # set directly; constructor wiring covered below
    session.dispatch("一")
    session.dispatch("二")
    session.dispatch("三")
    assert [c["reset"] for c in calls] == [True, True, True]


def test_fresh_flag_via_constructor():
    from agent_controller.repl import ChatSession

    calls = []

    def rt(agent, task, *, reset, planning, on_step=None):
        calls.append({"reset": reset})
        return "ok"

    session = ChatSession(object(), run_task=rt, fresh=True)
    session.dispatch("一")
    session.dispatch("二")
    assert [c["reset"] for c in calls] == [True, True]


def test_on_step_is_forwarded_to_run_task():
    from agent_controller.repl import ChatSession

    seen = {}
    sentinel = lambda step: None

    def rt(agent, task, *, reset, planning, on_step=None):
        seen["on_step"] = on_step
        return "ok"

    session = ChatSession(object(), run_task=rt, on_step=sentinel)
    session.dispatch("做点事")
    assert seen["on_step"] is sentinel


def test_task_dispatch_first_turn_resets_then_continues():
    session, calls = make_session()
    out1 = session.dispatch("打开计算器")
    assert out1.output == "ran:打开计算器"
    out2 = session.dispatch("再点等号")
    assert out2.output == "ran:再点等号"
    assert calls[0] == {"task": "打开计算器", "reset": True, "planning": False, "on_step": None}
    assert calls[1] == {"task": "再点等号", "reset": False, "planning": False, "on_step": None}


def test_reset_command_restarts_context_next_turn():
    session, calls = make_session()
    session.dispatch("第一步")          # reset=True
    session.dispatch("第二步")          # reset=False
    session.dispatch(":reset")          # arm reset
    session.dispatch("新话题")          # reset=True again
    assert [c["reset"] for c in calls] == [True, False, True]


def test_failed_turn_does_not_kill_session_or_flip_reset():
    def boom(agent, task, *, reset, planning, on_step=None):
        raise RuntimeError("kaboom")

    session, _ = make_session(run_task=boom)
    result = session.dispatch("会出错的任务")
    assert result.should_exit is False
    assert "kaboom" in result.output
    # _reset_next stays True because the turn never completed.
    assert session._reset_next is True


def test_debug_command_toggles_visual_debug(monkeypatch):
    import agent_controller.repl as repl

    monkeypatch.setattr(repl.settings, "debug_visual", False)
    session, calls = make_session()
    result = session.dispatch(":debug")
    assert "开启" in result.output
    assert repl.settings.debug_visual is True

    result = session.dispatch(":debug")
    assert "关闭" in result.output
    assert repl.settings.debug_visual is False
