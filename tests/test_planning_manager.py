from agent_controller.planning.manager import parse_subtasks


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


def test_parse_skips_dict_items_without_goal():
    raw = '[{"context": "no goal"}, {"goal": "real"}]'
    subs = parse_subtasks(raw)
    assert [s.goal for s in subs] == ["real"]
