from agent_controller.planning.judge import Judge
from agent_controller.planning.models import JudgeResult, Plan, Subtask


def _judge_with_reply(reply):
    j = Judge(model="test-model", api_key="x", base_url="")
    j._complete = lambda prompt, system: reply
    return j


def _candidates():
    return [
        Plan(subtasks=[Subtask(goal="a1"), Subtask(goal="a2")]),
        Plan(subtasks=[Subtask(goal="b1")]),
        Plan(subtasks=[Subtask(goal="c1"), Subtask(goal="c2"), Subtask(goal="c3")]),
    ]


def test_select_parses_best_index():
    j = _judge_with_reply('{"best": 1, "reason": "最简洁"}')
    res = j.select("task", _candidates(), "markup")
    assert isinstance(res, JudgeResult)
    assert res.best_index == 1
    assert res.reason == "最简洁"


def test_select_parses_index_from_surrounding_prose():
    j = _judge_with_reply('我选择：{"best": 2, "reason": "覆盖最全"} 完成')
    res = j.select("task", _candidates(), "markup")
    assert res.best_index == 2


def test_select_invalid_json_falls_back_to_zero():
    j = _judge_with_reply("这不是 JSON")
    res = j.select("task", _candidates(), "markup")
    assert res.best_index == 0


def test_select_out_of_range_index_is_clamped():
    j = _judge_with_reply('{"best": 5, "reason": "x"}')  # only 3 candidates → clamp to 2
    res = j.select("task", _candidates(), "markup")
    assert res.best_index == 2


def test_select_negative_index_is_clamped_to_zero():
    j = _judge_with_reply('{"best": -3, "reason": "x"}')
    res = j.select("task", _candidates(), "markup")
    assert res.best_index == 0


def test_select_empty_candidates_returns_zero_no_crash():
    j = _judge_with_reply('{"best": 1}')
    res = j.select("task", [], "markup")
    assert res.best_index == 0
    assert res.reason == ""


def test_select_llm_failure_falls_back_to_zero():
    j = Judge(model="test-model", api_key="x")

    def boom(prompt, system):
        raise RuntimeError("network down")

    j._complete = boom
    res = j.select("task", _candidates(), "markup")
    assert res.best_index == 0
