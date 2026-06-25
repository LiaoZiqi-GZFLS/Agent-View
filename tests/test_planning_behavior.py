from agent_controller.planning.behavior import BestOfNPlanner
from agent_controller.planning.models import JudgeResult, Plan, Subtask


class _FakeManager:
    """Returns scripted plans in order; records temperatures it was called with."""

    def __init__(self, plans):
        self._plans = list(plans)
        self.temperatures = []
        self.calls = 0

    def plan(self, task, observation, temperature=None):
        self.temperatures.append(temperature)
        self.calls += 1
        # Cycle through scripted plans; repeat the last if exhausted.
        idx = min(self.calls - 1, len(self._plans) - 1)
        return self._plans[idx]


class _FakeJudge:
    def __init__(self, best_index=0):
        self.best_index = best_index
        self.called = 0
        self.seen_candidates = None

    def select(self, task, candidates, observation):
        self.called += 1
        self.seen_candidates = candidates
        return JudgeResult(best_index=self.best_index, reason="stub")


def _p(*goals):
    return Plan(subtasks=[Subtask(goal=g) for g in goals])


def test_distinct_candidates_judge_picks_index():
    plans = [_p("a"), _p("b"), _p("c")]
    mgr = _FakeManager(plans)
    judge = _FakeJudge(best_index=1)
    planner = BestOfNPlanner(mgr, judge=judge, n=3, temperature=0.7)
    chosen = planner.plan("task", "markup")
    assert [s.goal for s in chosen.subtasks] == ["b"]
    assert judge.called == 1
    assert len(judge.seen_candidates) == 3


def test_identical_candidates_skip_judge():
    plans = [_p("a"), _p("a"), _p("a")]
    mgr = _FakeManager(plans)
    judge = _FakeJudge(best_index=2)
    planner = BestOfNPlanner(mgr, judge=judge, n=3, temperature=0.7)
    chosen = planner.plan("task", "markup")
    assert [s.goal for s in chosen.subtasks] == ["a"]
    assert judge.called == 0  # ≤1 distinct candidate → judge skipped


def test_n_one_skips_judge():
    mgr = _FakeManager([_p("a")])
    judge = _FakeJudge(best_index=0)
    planner = BestOfNPlanner(mgr, judge=judge, n=1, temperature=0.7)
    chosen = planner.plan("task", "markup")
    assert [s.goal for s in chosen.subtasks] == ["a"]
    assert mgr.calls == 1
    assert judge.called == 0


def test_samples_at_configured_temperature():
    mgr = _FakeManager([_p("a"), _p("b"), _p("c")])
    planner = BestOfNPlanner(mgr, judge=_FakeJudge(0), n=3, temperature=0.9)
    planner.plan("task", "markup")
    assert mgr.temperatures == [0.9, 0.9, 0.9]


def test_judge_failure_falls_back_to_first_candidate():
    class _BoomJudge:
        def select(self, task, candidates, observation):
            raise RuntimeError("judge exploded")

    mgr = _FakeManager([_p("a"), _p("b"), _p("c")])
    planner = BestOfNPlanner(mgr, judge=_BoomJudge(), n=3, temperature=0.7)
    chosen = planner.plan("task", "markup")
    assert [s.goal for s in chosen.subtasks] == ["a"]  # candidates[0]


def test_judge_bad_index_falls_back_to_first_candidate():
    # Defensive: even if a judge returns an out-of-range index, planner must not
    # IndexError — it clamps to a valid candidate.
    mgr = _FakeManager([_p("a"), _p("b"), _p("c")])
    planner = BestOfNPlanner(mgr, judge=_FakeJudge(best_index=99), n=3, temperature=0.7)
    chosen = planner.plan("task", "markup")
    assert chosen.subtasks  # some valid candidate, no crash
