from agent_controller.planning.manager import Manager, parse_subtasks
from agent_controller.planning.models import Plan, Subtask, SubtaskOutcome


def test_parse_valid_json_array_of_dicts():
    raw = '[{"goal": "打开计算器", "context": "用开始菜单"}, {"goal": "输入 1+1"}]'
    subs = parse_subtasks(raw)
    assert [s.goal for s in subs] == ["打开计算器", "输入 1+1"]
    assert subs[0].context == "用开始菜单"
    assert subs[1].context == ""


def test_parse_json_with_surrounding_prose_and_fence():
    raw = '好的，计划如下：\n```json\n[{"goal": "a"}, {"goal": "b"}]\n```\n完成。'
    subs = parse_subtasks(raw)
    assert [s.goal for s in subs] == ["a", "b"]


def test_parse_empty_json_array_returns_empty_list():
    # A valid empty array must stay empty (replan uses [] to mean "done"),
    # NOT fall through to line parsing.
    assert parse_subtasks("[]") == []


def test_parse_array_of_strings():
    raw = '["打开计算器", "输入 1+1"]'
    subs = parse_subtasks(raw)
    assert [s.goal for s in subs] == ["打开计算器", "输入 1+1"]


def test_parse_malformed_falls_back_to_lines():
    raw = "打开计算器\n输入 1+1\n读取结果"
    subs = parse_subtasks(raw)
    assert [s.goal for s in subs] == ["打开计算器", "输入 1+1", "读取结果"]


def test_parse_malformed_json_falls_back_to_lines():
    raw = "[{'goal': broken"  # not valid JSON
    subs = parse_subtasks(raw)
    assert len(subs) == 1
    assert subs[0].goal == "[{'goal': broken"


def test_parse_empty_string_returns_empty():
    assert parse_subtasks("") == []
    assert parse_subtasks(None) == []


def test_parse_line_fallback_strips_markdown_markers():
    # No JSON brackets → line fallback. Numbered/bulleted markers must not leak
    # into the goal text.
    raw = "1. 打开计算器\n- 输入 1+1\n* 读取结果\n2) 关闭窗口"
    subs = parse_subtasks(raw)
    assert [s.goal for s in subs] == ["打开计算器", "输入 1+1", "读取结果", "关闭窗口"]


def test_parse_skips_dict_items_without_goal():
    raw = '[{"context": "no goal"}, {"goal": "real"}]'
    subs = parse_subtasks(raw)
    assert [s.goal for s in subs] == ["real"]


def _manager_with_reply(reply):
    """Build a Manager whose LLM call is stubbed to return `reply`."""
    m = Manager(model="test-model", api_key="x", base_url="")
    m._complete = lambda prompt, system: reply  # bypass litellm
    return m


def test_manager_plan_parses_subtasks():
    m = _manager_with_reply('[{"goal": "open"}, {"goal": "type"}]')
    plan = m.plan("do stuff", "screen markup")
    assert isinstance(plan, Plan)
    assert [s.goal for s in plan.subtasks] == ["open", "type"]


def test_manager_plan_empty_reply_falls_back_to_single_subtask():
    m = _manager_with_reply("[]")  # planner returned nothing usable
    plan = m.plan("do the whole thing", "markup")
    assert len(plan.subtasks) == 1
    assert plan.subtasks[0].goal == "do the whole thing"


def test_manager_plan_llm_error_falls_back_to_single_subtask():
    m = Manager(model="test-model", api_key="x")

    def boom(prompt, system):
        raise RuntimeError("network down")

    m._complete = boom
    plan = m.plan("whole task", "markup")
    assert len(plan.subtasks) == 1
    assert plan.subtasks[0].goal == "whole task"


def test_manager_replan_empty_means_done():
    m = _manager_with_reply("[]")
    out = SubtaskOutcome(subtask=Subtask(goal="last"), result="ok")
    plan = m.replan("task", [Subtask(goal="last", status="done", done=True)], [], "markup", out)
    assert plan.subtasks == []


def test_manager_replan_returns_revised_list():
    m = _manager_with_reply('[{"goal": "next step"}]')
    out = SubtaskOutcome(subtask=Subtask(goal="prev"), result="ok")
    plan = m.replan("task", [], [Subtask(goal="old")], "markup", out)
    assert [s.goal for s in plan.subtasks] == ["next step"]


def test_manager_replan_llm_error_keeps_remaining():
    m = Manager(model="test-model", api_key="x")

    def boom(prompt, system):
        raise RuntimeError("down")

    m._complete = boom
    remaining = [Subtask(goal="keep me", context="ctx")]
    out = SubtaskOutcome(subtask=Subtask(goal="prev"), result="ok")
    plan = m.replan("task", [], remaining, "markup", out)
    assert [s.goal for s in plan.subtasks] == ["keep me"]
    assert plan.subtasks[0].context == "ctx"
    assert plan.subtasks[0].status == "pending"  # fresh pending copies


def test_manager_plan_default_omits_temperature():
    # Back-compat: a 2-arg _complete stub must still work (no temperature passed).
    seen = {}
    m = Manager(model="test-model", api_key="x")
    m._complete = lambda prompt, system: seen.setdefault("args", (prompt, system)) and '[{"goal": "a"}]'
    plan = m.plan("task", "markup")
    assert [s.goal for s in plan.subtasks] == ["a"]
    assert "args" in seen  # called with exactly (prompt, system)


def test_manager_plan_passes_temperature_when_set():
    seen = {}

    def stub(prompt, system, temperature=None):
        seen["temperature"] = temperature
        return '[{"goal": "a"}]'

    m = Manager(model="test-model", api_key="x")
    m._complete = stub
    m.plan("task", "markup", temperature=0.7)
    assert seen["temperature"] == 0.7
