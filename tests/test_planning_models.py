from agent_controller.planning.models import Plan, Subtask, SubtaskOutcome


def test_next_pending_returns_first_pending():
    plan = Plan(subtasks=[Subtask(goal="a"), Subtask(goal="b")])
    assert plan.next_pending().goal == "a"


def test_next_pending_skips_done_and_failed():
    a = Subtask(goal="a", status="done", done=True)
    b = Subtask(goal="b", status="failed")
    c = Subtask(goal="c")
    plan = Plan(subtasks=[a, b, c])
    assert plan.next_pending().goal == "c"


def test_next_pending_none_when_nothing_pending():
    plan = Plan(subtasks=[Subtask(goal="a", status="done", done=True)])
    assert plan.next_pending() is None


def test_remaining_and_completed():
    a = Subtask(goal="a", status="done", done=True)
    b = Subtask(goal="b")
    c = Subtask(goal="c", status="failed")
    plan = Plan(subtasks=[a, b, c])
    assert [s.goal for s in plan.completed()] == ["a"]
    assert [s.goal for s in plan.remaining()] == ["b"]  # only pending counts as remaining


def test_subtask_outcome_defaults():
    sub = Subtask(goal="a")
    out = SubtaskOutcome(subtask=sub, result="ok")
    assert out.error is False
    assert out.observation_changed is False
    assert out.subtask is sub


def test_subtask_defaults():
    sub = Subtask(goal="open calc")
    assert sub.context == ""
    assert sub.done is False
    assert sub.status == "pending"
