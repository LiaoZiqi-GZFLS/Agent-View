from unittest.mock import patch

from agent_controller.planning.models import Plan, Subtask, SubtaskOutcome
from agent_controller.planning.orchestrator import Orchestrator


class _FakeManager:
    """Returns a scripted initial plan, then scripted replans (then empty)."""

    def __init__(self, plan, replans=None):
        self._plan = plan
        self._replans = list(replans or [])
        self.replan_calls = 0

    def plan(self, task, observation):
        return self._plan

    def replan(self, task, completed, remaining, observation, last_outcome):
        self.replan_calls += 1
        if self._replans:
            return self._replans.pop(0)
        return Plan(subtasks=[])  # signal DONE


class _FakeWorker:
    def __init__(self, outcomes=None):
        self._outcomes = list(outcomes or [])
        self.calls = []

    def run(self, subtask, context=""):
        self.calls.append(subtask.goal)
        if self._outcomes:
            spec = self._outcomes.pop(0)
        else:
            spec = {"error": False}
        return SubtaskOutcome(
            subtask=subtask,
            result=spec.get("result", "ok"),
            error=spec.get("error", False),
        )


def _patch_orch_settings(replan=True, max_subtasks=20, max_failures=3):
    st = patch("agent_controller.planning.orchestrator.settings").start()
    st.planning_replan = replan
    st.planning_max_subtasks = max_subtasks
    st.planning_max_failures = max_failures
    st.planning_bon_enabled = False  # Phase 4: off unless a test opts in
    return st


def _make_orch(manager, worker):
    return Orchestrator(
        agent=object(),
        manager=manager,
        worker=worker,
        perceive=lambda: "",
        capture=lambda: None,
    )


def test_plan_once_runs_all_subtasks_then_done():
    _patch_orch_settings(replan=False)
    try:
        manager = _FakeManager(Plan(subtasks=[Subtask(goal="a"), Subtask(goal="b")]))
        worker = _FakeWorker()
        result = _make_orch(manager, worker).run("task")
        assert worker.calls == ["a", "b"]
        assert "all subtasks done" in result
        assert manager.replan_calls == 0
    finally:
        patch.stopall()


def test_replan_advances_until_empty():
    _patch_orch_settings(replan=True)
    try:
        manager = _FakeManager(
            Plan(subtasks=[Subtask(goal="a")]),
            replans=[Plan(subtasks=[Subtask(goal="b")])],  # then default empty → DONE
        )
        worker = _FakeWorker()
        result = _make_orch(manager, worker).run("task")
        assert worker.calls == ["a", "b"]
        assert "all subtasks done" in result
    finally:
        patch.stopall()


def test_consecutive_failures_abort():
    _patch_orch_settings(replan=False, max_failures=2)
    try:
        manager = _FakeManager(
            Plan(subtasks=[Subtask(goal="a"), Subtask(goal="b"), Subtask(goal="c")])
        )
        worker = _FakeWorker(outcomes=[{"error": True}, {"error": True}])
        result = _make_orch(manager, worker).run("task")
        assert worker.calls == ["a", "b"]
        assert "max failures" in result
    finally:
        patch.stopall()


def test_subtask_cap_terminates():
    _patch_orch_settings(replan=False, max_subtasks=2)
    try:
        manager = _FakeManager(
            Plan(subtasks=[Subtask(goal="a"), Subtask(goal="b"), Subtask(goal="c")])
        )
        worker = _FakeWorker()
        result = _make_orch(manager, worker).run("task")
        assert worker.calls == ["a", "b"]
        assert "max subtasks" in result
    finally:
        patch.stopall()


def test_failure_then_success_resets_counter():
    _patch_orch_settings(replan=False, max_failures=2)
    try:
        manager = _FakeManager(
            Plan(subtasks=[Subtask(goal="a"), Subtask(goal="b"), Subtask(goal="c")])
        )
        # fail, succeed, fail → never two in a row → all three run, then DONE
        worker = _FakeWorker(
            outcomes=[{"error": True}, {"error": False}, {"error": True}]
        )
        result = _make_orch(manager, worker).run("task")
        assert worker.calls == ["a", "b", "c"]
        assert "all subtasks done" in result
    finally:
        patch.stopall()


def test_unexpected_error_falls_back_to_flat_run():
    _patch_orch_settings(replan=False)
    try:
        class _BoomManager:
            def plan(self, task, observation):
                raise RuntimeError("planner exploded hard")

        class _FlatAgent:
            def __init__(self):
                self.calls = []

            def run(self, task, reset=False):
                self.calls.append(task)
                return "flat-result"

        agent = _FlatAgent()
        orch = Orchestrator(
            agent=agent,
            manager=_BoomManager(),
            worker=_FakeWorker(),
            perceive=lambda: "",
            capture=lambda: None,
        )
        result = orch.run("task")
        assert result == "flat-result"
        assert agent.calls == ["task"]
    finally:
        patch.stopall()


def test_bon_enabled_routes_initial_plan_through_bestofn():
    st = _patch_orch_settings(replan=False)
    st.planning_bon_enabled = True
    try:
        manager = _FakeManager(Plan(subtasks=[Subtask(goal="a")]))
        worker = _FakeWorker()
        with patch(
            "agent_controller.planning.orchestrator.BestOfNPlanner"
        ) as MockBoN:
            MockBoN.return_value.plan.return_value = Plan(subtasks=[Subtask(goal="z")])
            result = _make_orch(manager, worker).run("task")
        MockBoN.assert_called_once_with(manager)
        MockBoN.return_value.plan.assert_called_once()
        assert worker.calls == ["z"]  # plan came from BestOfNPlanner, not manager
        assert "all subtasks done" in result
    finally:
        patch.stopall()


def test_bon_disabled_uses_manager_directly():
    st = _patch_orch_settings(replan=False)
    st.planning_bon_enabled = False
    try:
        manager = _FakeManager(Plan(subtasks=[Subtask(goal="a")]))
        worker = _FakeWorker()
        with patch(
            "agent_controller.planning.orchestrator.BestOfNPlanner"
        ) as MockBoN:
            result = _make_orch(manager, worker).run("task")
        MockBoN.assert_not_called()
        assert worker.calls == ["a"]
        assert "all subtasks done" in result
    finally:
        patch.stopall()


def test_succeeded_true_when_all_done():
    _patch_orch_settings(replan=False)
    try:
        orch = _make_orch(_FakeManager(Plan(subtasks=[Subtask(goal="a")])), _FakeWorker())
        orch.run("task")
        assert orch.succeeded is True
    finally:
        patch.stopall()


def test_succeeded_false_on_max_failures():
    _patch_orch_settings(replan=False, max_failures=2)
    try:
        manager = _FakeManager(
            Plan(subtasks=[Subtask(goal="a"), Subtask(goal="b"), Subtask(goal="c")])
        )
        worker = _FakeWorker(outcomes=[{"error": True}, {"error": True}])
        orch = _make_orch(manager, worker)
        orch.run("task")
        assert orch.succeeded is False
    finally:
        patch.stopall()


def test_succeeded_false_on_subtask_cap():
    _patch_orch_settings(replan=False, max_subtasks=1)
    try:
        manager = _FakeManager(Plan(subtasks=[Subtask(goal="a"), Subtask(goal="b")]))
        orch = _make_orch(manager, _FakeWorker())
        orch.run("task")
        assert orch.succeeded is False
    finally:
        patch.stopall()


def test_error_after_action_does_not_rerun_whole_task():
    # A Worker began acting (side effects possible), then something raised. The
    # orchestrator must NOT fall back to a full agent.run (which would duplicate
    # irreversible desktop actions); it reports the interruption and marks failed.
    _patch_orch_settings(replan=False)
    try:
        class _BoomWorker:
            def __init__(self):
                self.calls = []

            def run(self, subtask, context=""):
                self.calls.append(subtask.goal)
                raise RuntimeError("worker exploded mid-action")

        class _FlatAgent:
            def __init__(self):
                self.calls = []

            def run(self, task, reset=False):
                self.calls.append(task)
                return "flat-result"

        agent = _FlatAgent()
        worker = _BoomWorker()
        orch = Orchestrator(
            agent=agent,
            manager=_FakeManager(Plan(subtasks=[Subtask(goal="a")])),
            worker=worker,
            perceive=lambda: "",
            capture=lambda: None,
        )
        result = orch.run("task")
        assert worker.calls == ["a"]       # the worker did act
        assert agent.calls == []           # but the whole task was NOT re-run
        assert "中断" in result
        assert orch.succeeded is False
    finally:
        patch.stopall()


def test_error_before_action_still_falls_back_to_flat_run():
    # Failure before any Worker acted is safe to re-run flat (no side effects yet).
    _patch_orch_settings(replan=False)
    try:
        class _BoomManager:
            def plan(self, task, observation):
                raise RuntimeError("planner exploded before acting")

        class _FlatAgent:
            def __init__(self):
                self.calls = []

            def run(self, task, reset=False):
                self.calls.append(task)
                return "flat-result"

        agent = _FlatAgent()
        orch = Orchestrator(
            agent=agent,
            manager=_BoomManager(),
            worker=_FakeWorker(),
            perceive=lambda: "",
            capture=lambda: None,
        )
        result = orch.run("task")
        assert result == "flat-result"
        assert agent.calls == ["task"]
        assert orch.succeeded is False
    finally:
        patch.stopall()
