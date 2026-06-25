# Phase 4: Behavior Best-of-N Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add opt-in plan-level Best-of-N to the planning layer — for the *initial* task plan only, sample N candidate decompositions and use one listwise LLM judge to pick the best against the current screen, before any action runs.

**Architecture:** A thin `BestOfNPlanner` sits **above** the existing `Manager` (which is untouched except for an optional `temperature` seam). `BestOfNPlanner.plan` calls `Manager.plan` N times at non-zero temperature, dedups structurally, and — only when ≥2 distinct candidates remain — asks a new `Judge` to select one via a single listwise LLM call. The `Orchestrator` routes the initial plan through `BestOfNPlanner` when `planning_bon_enabled` is on, else through `Manager` directly. Every layer degrades to `candidates[0]` (= today's single-plan behavior); `Orchestrator.run` already falls back to a flat `agent.run` on any exception.

**Tech Stack:** Python, `litellm.completion`, `pydantic-settings` config, `pytest` with the `_complete`-override stub pattern (no network).

**Spec:** `docs/superpowers/specs/2026-06-25-behavior-best-of-n-phase4-design.md`

---

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `src/agent_controller/config.py` | Settings | Add 4 `planning_bon_*` / `planning_judge_model` fields |
| `src/agent_controller/planning/models.py` | Planning data models | Add `JudgeResult` dataclass |
| `src/agent_controller/planning/manager.py` | LLM planning role | Add optional `temperature` to `plan`/`_complete` (back-compatible) |
| `src/agent_controller/planning/judge.py` | **New** — listwise plan-selection role | `Judge.select(task, candidates, observation) -> JudgeResult` |
| `src/agent_controller/planning/behavior.py` | **New** — Bo-N orchestration role | `BestOfNPlanner.plan(task, observation) -> Plan` |
| `src/agent_controller/planning/orchestrator.py` | plan→execute→replan loop | Route initial plan through Bo-N when enabled |
| `tests/test_config.py` | Config defaults test | Add Phase 4 default assertions |
| `tests/test_planning_manager.py` | Manager tests | Add temperature-seam tests |
| `tests/test_planning_judge.py` | **New** — Judge tests | parse/clamp/empty/fallback |
| `tests/test_planning_behavior.py` | **New** — BestOfNPlanner tests | dedup/skip-judge/select/fallback |
| `tests/test_planning_orchestrator.py` | Orchestrator tests | Set `planning_bon_enabled=False` in setup; add enabled-path test |
| `CLAUDE.md`, `README.md`, `.env.example` | Docs | Document Phase 4 + 4 knobs |

---

## Task 1: Config fields for Phase 4

**Files:**
- Modify: `src/agent_controller/config.py:78` (after `planning_replan`)
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_config.py`:

```python
def test_phase4_bon_config_defaults():
    s = Settings()
    assert s.planning_bon_enabled is False
    assert s.planning_bon_n == 3
    assert s.planning_bon_temperature == 0.7
    assert s.planning_judge_model == ""


def test_phase4_bon_env_overrides(monkeypatch):
    monkeypatch.setenv("PLANNING_BON_ENABLED", "true")
    monkeypatch.setenv("PLANNING_BON_N", "5")
    monkeypatch.setenv("PLANNING_BON_TEMPERATURE", "0.9")
    monkeypatch.setenv("PLANNING_JUDGE_MODEL", "gpt-4o")
    from agent_controller.config import Settings
    s = Settings()
    assert s.planning_bon_enabled is True
    assert s.planning_bon_n == 5
    assert s.planning_bon_temperature == 0.9
    assert s.planning_judge_model == "gpt-4o"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py::test_phase4_bon_config_defaults -v`
Expected: FAIL with `AttributeError: 'Settings' object has no attribute 'planning_bon_enabled'`

- [ ] **Step 3: Write minimal implementation**

In `src/agent_controller/config.py`, insert immediately after line 78 (`planning_replan: bool = True ...`) and before the blank line preceding `# Phase 3`:

```python
    # Phase 4: plan-level Behavior Best-of-N (opt-in; adds N-1 LLM calls).
    planning_bon_enabled: bool = False       # master switch (default off — extra cost)
    planning_bon_n: int = 3                   # candidate plans to sample
    planning_bon_temperature: float = 0.7     # sampling temperature for diversity
    planning_judge_model: str = ""            # "" → planning_model → llm_model
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_config.py::test_phase4_bon_config_defaults tests/test_config.py::test_phase4_bon_env_overrides -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/config.py tests/test_config.py
git commit -m "feat(planning): add Phase 4 Best-of-N config fields"
```

---

## Task 2: `JudgeResult` model

**Files:**
- Modify: `src/agent_controller/planning/models.py` (append after `SubtaskOutcome`)
- Test: `tests/test_planning_judge.py` (created in Task 4; this task adds no test of its own — `JudgeResult` is a trivial dataclass exercised by the Judge tests)

- [ ] **Step 1: Write the implementation**

Append to `src/agent_controller/planning/models.py`:

```python
@dataclass
class JudgeResult:
    """Outcome of a listwise plan comparison (Phase 4). Ephemeral — not persisted."""

    best_index: int = 0    # index into the candidate list; always valid (clamped)
    reason: str = ""       # judge's short rationale (for logging/markup)
```

- [ ] **Step 2: Verify it imports**

Run: `python -c "from agent_controller.planning.models import JudgeResult; print(JudgeResult())"`
Expected: prints `JudgeResult(best_index=0, reason='')`

- [ ] **Step 3: Commit**

```bash
git add src/agent_controller/planning/models.py
git commit -m "feat(planning): add JudgeResult model for Best-of-N"
```

---

## Task 3: Manager `temperature` seam (back-compatible)

**Files:**
- Modify: `src/agent_controller/planning/manager.py:80-109`
- Test: `tests/test_planning_manager.py`

**Why back-compat matters:** existing test stubs use `m._complete = lambda prompt, system: reply` (2 args). The default `plan(...)` call MUST still invoke `_complete(prompt, system)` with exactly 2 args. Only when a caller passes a non-`None` temperature do we add the third arg.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_planning_manager.py`:

```python
def test_manager_plan_default_omits_temperature():
    # Back-compat: a 2-arg _complete stub must still work (no temperature passed).
    seen = {}
    m = Manager(model="test-model", api_key="x")
    m._complete = lambda prompt, system: seen.setdefault("args", (prompt, system)) or '[{"goal": "a"}]'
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_planning_manager.py::test_manager_plan_passes_temperature_when_set -v`
Expected: FAIL — `plan()` got an unexpected keyword argument `temperature`

- [ ] **Step 3: Write minimal implementation**

In `src/agent_controller/planning/manager.py`, replace the `_complete` and `plan` methods (lines 80-109) with:

```python
    def _complete(self, prompt: str, system: str, temperature=None) -> str:
        """One LLM round-trip. Overridden in tests.

        temperature is threaded only when not None so the default planning call
        is byte-for-byte unchanged (and 2-arg test stubs keep working).
        """
        kwargs = {}
        if temperature is not None:
            kwargs["temperature"] = temperature
        resp = litellm.completion(
            model=self.model,
            api_key=self.api_key or None,
            api_base=self.base_url or None,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            **kwargs,
        )
        choice = resp.choices[0] if resp.choices else None
        message = getattr(choice, "message", None) if choice else None
        content = getattr(message, "content", None) if message else None
        return (content or "").strip()

    def plan(self, task: str, observation: str, temperature=None) -> Plan:
        prompt = (
            f"用户任务：{task}\n\n"
            f"当前屏幕：\n{observation}\n\n"
            "请把任务拆解为有序子任务。"
        )
        try:
            if temperature is None:
                raw = self._complete(prompt, _PLAN_SYS)
            else:
                raw = self._complete(prompt, _PLAN_SYS, temperature=temperature)
            subs = parse_subtasks(raw)
        except Exception:  # noqa: BLE001 - planning must never break the run
            logger.warning("Manager.plan failed; falling back to single subtask", exc_info=True)
            subs = []
        if not subs:
            subs = [Subtask(goal=task)]
        return Plan(subtasks=subs)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_planning_manager.py -v`
Expected: PASS (all existing + 2 new tests green — the default-path tests still use 2-arg stubs)

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/planning/manager.py tests/test_planning_manager.py
git commit -m "feat(planning): thread optional temperature through Manager.plan"
```

---

## Task 4: `Judge` — listwise plan selection

**Files:**
- Create: `src/agent_controller/planning/judge.py`
- Test: `tests/test_planning_judge.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_planning_judge.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_planning_judge.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.planning.judge'`

- [ ] **Step 3: Write minimal implementation**

Create `src/agent_controller/planning/judge.py`:

```python
"""Judge: the listwise plan-selection role (Phase 4, Behavior Best-of-N).

Given N candidate plans for the same task and the current screen, one LLM call
ranks them and returns the best index. Pure scoring — knows nothing about tools
or execution. Never raises: any LLM/parse failure degrades to best_index=0,
which equals picking the first candidate (today's single-plan behavior).
"""

import json
import logging
from typing import List, Optional

import litellm

from agent_controller.config import settings
from agent_controller.planning.models import JudgeResult, Plan

logger = logging.getLogger(__name__)


_JUDGE_SYS = (
    "你是一个桌面自动化任务的计划评审员。给定同一个任务的多个候选计划，"
    "请选出最可能在当前屏幕上成功完成任务的那个：优先正确、具体、步骤顺序合理、"
    "粒度适中的拆解。只输出一个 JSON 对象，形如 "
    '{"best": <候选编号>, "reason": "<一句话理由>"}，候选编号从 0 开始，不要输出多余文字。'
)


def _render_candidates(candidates: List[Plan]) -> str:
    """Number each candidate 0..N-1, listing its ordered subtask goals."""
    blocks = []
    for i, plan in enumerate(candidates):
        goals = "；".join(s.goal for s in plan.subtasks) or "（空计划）"
        blocks.append(f"候选 {i}：{goals}")
    return "\n".join(blocks)


class Judge:
    """LLM plan-comparison role. One listwise call; total and side-effect-free."""

    def __init__(self, model: str = "", api_key=None, base_url: str = ""):
        self.model = (
            model
            or settings.planning_judge_model
            or settings.planning_model
            or settings.llm_model
        )
        self.api_key = api_key if api_key is not None else settings.llm_api_key
        self.base_url = base_url or settings.llm_base_url

    def _complete(self, prompt: str, system: str) -> str:
        """One LLM round-trip. Overridden in tests."""
        resp = litellm.completion(
            model=self.model,
            api_key=self.api_key or None,
            api_base=self.base_url or None,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        choice = resp.choices[0] if resp.choices else None
        message = getattr(choice, "message", None) if choice else None
        content = getattr(message, "content", None) if message else None
        return (content or "").strip()

    def select(self, task: str, candidates: List[Plan], observation: str) -> JudgeResult:
        n = len(candidates)
        if n == 0:
            return JudgeResult(best_index=0, reason="")
        if n == 1:
            return JudgeResult(best_index=0, reason="单一候选")

        prompt = (
            f"用户任务：{task}\n\n"
            f"当前屏幕：\n{observation}\n\n"
            f"候选计划：\n{_render_candidates(candidates)}\n\n"
            "请选出最佳候选。"
        )
        try:
            raw = self._complete(prompt, _JUDGE_SYS)
            idx, reason = _parse_choice(raw)
        except Exception:  # noqa: BLE001 - judging must never break the run
            logger.warning("Judge.select failed; defaulting to candidate 0", exc_info=True)
            return JudgeResult(best_index=0, reason="评审失败，回退首个候选")
        # Clamp into [0, n-1]; never trust the model's index.
        idx = max(0, min(idx, n - 1))
        return JudgeResult(best_index=idx, reason=reason)


def _parse_choice(raw: str) -> "tuple[int, str]":
    """Extract (best_index, reason) from an LLM reply. Tolerant; raises only on
    truly unparseable input (caught by the caller)."""
    text = (raw or "").strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        data = json.loads(text[start : end + 1])
        if isinstance(data, dict):
            idx = int(data.get("best", 0))
            reason = str(data.get("reason", "")).strip()
            return idx, reason
    # No JSON object found → treat as a fallback to candidate 0.
    return 0, ""
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_planning_judge.py -v`
Expected: PASS (7 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/planning/judge.py tests/test_planning_judge.py
git commit -m "feat(planning): add listwise Judge for Best-of-N plan selection"
```

---

## Task 5: `BestOfNPlanner` — sample, dedup, judge

**Files:**
- Create: `src/agent_controller/planning/behavior.py`
- Test: `tests/test_planning_behavior.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_planning_behavior.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_planning_behavior.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.planning.behavior'`

- [ ] **Step 3: Write minimal implementation**

Create `src/agent_controller/planning/behavior.py`:

```python
"""BestOfNPlanner: plan-level Behavior Best-of-N (Phase 4).

Samples N candidate plans from the Manager at non-zero temperature, dedups them
structurally, and — only when ≥2 distinct candidates remain — asks the Judge to
pick one via a single listwise LLM call. Pure orchestration: no side effects, no
actions taken. Never raises; every failure mode degrades to candidates[0], which
equals today's single-plan behavior.
"""

import logging
from typing import List, Optional

from agent_controller.config import settings
from agent_controller.planning.judge import Judge
from agent_controller.planning.manager import Manager
from agent_controller.planning.models import Plan

logger = logging.getLogger(__name__)


def _plan_key(plan: Plan):
    """Structural identity of a plan: the tuple of its ordered subtask goals."""
    return tuple(s.goal for s in plan.subtasks)


class BestOfNPlanner:
    def __init__(
        self,
        manager: Manager,
        judge: Optional[Judge] = None,
        n: Optional[int] = None,
        temperature: Optional[float] = None,
    ):
        self.manager = manager
        self.judge = judge or Judge()
        self.n = n if n is not None else settings.planning_bon_n
        self.temperature = (
            temperature if temperature is not None else settings.planning_bon_temperature
        )

    def plan(self, task: str, observation: str) -> Plan:
        # 1. Sample up to n candidates. Manager.plan already never raises.
        candidates: List[Plan] = []
        for _ in range(max(1, self.n)):
            candidates.append(
                self.manager.plan(task, observation, temperature=self.temperature)
            )

        # 2. Deduplicate by structural key, preserving order.
        distinct: List[Plan] = []
        seen = set()
        for plan in candidates:
            key = _plan_key(plan)
            if key not in seen:
                seen.add(key)
                distinct.append(plan)

        # 3. ≤1 distinct candidate → no judging needed.
        if len(distinct) <= 1:
            return distinct[0] if distinct else candidates[0]

        # 4. Listwise judge selects the best; any failure → first candidate.
        try:
            result = self.judge.select(task, distinct, observation)
            idx = max(0, min(result.best_index, len(distinct) - 1))
            logger.info("Best-of-N chose candidate %d: %s", idx, result.reason)
            return distinct[idx]
        except Exception:  # noqa: BLE001 - Bo-N must never break the run
            logger.warning("BestOfNPlanner judging failed; using first candidate", exc_info=True)
            return distinct[0]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_planning_behavior.py -v`
Expected: PASS (6 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/planning/behavior.py tests/test_planning_behavior.py
git commit -m "feat(planning): add BestOfNPlanner (sample, dedup, judge)"
```

---

## Task 6: Orchestrator routing + fix existing orchestrator test setup

**Files:**
- Modify: `src/agent_controller/planning/orchestrator.py:64-65` (`_run` initial plan line)
- Modify: `tests/test_planning_orchestrator.py:43-48` (`_patch_orch_settings`)
- Test: `tests/test_planning_orchestrator.py`

**Critical:** `_patch_orch_settings` returns a `MagicMock` settings stub. The new `_run` reads `settings.planning_bon_enabled`, which on a raw MagicMock is **truthy** — that would route every existing orchestrator test through `BestOfNPlanner` (and real `Judge`/`Manager` construction). The setup helper MUST explicitly set it `False`.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_planning_orchestrator.py` (and update `_patch_orch_settings` per Step 3 first so the existing tests don't break):

```python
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
```

- [ ] **Step 2: Run the new test to verify it fails**

Run: `pytest tests/test_planning_orchestrator.py::test_bon_enabled_routes_initial_plan_through_bestofn -v`
Expected: FAIL — `BestOfNPlanner` is not imported in `orchestrator`, so the patch target does not exist (`AttributeError`/`ModuleNotFoundError`), or the route is never taken.

- [ ] **Step 3: Update `_patch_orch_settings` (set Bo-N off by default)**

In `tests/test_planning_orchestrator.py`, replace `_patch_orch_settings` (lines 43-48) with:

```python
def _patch_orch_settings(replan=True, max_subtasks=20, max_failures=3):
    st = patch("agent_controller.planning.orchestrator.settings").start()
    st.planning_replan = replan
    st.planning_max_subtasks = max_subtasks
    st.planning_max_failures = max_failures
    st.planning_bon_enabled = False  # Phase 4: off unless a test opts in
    return st
```

- [ ] **Step 4: Write the orchestrator implementation**

In `src/agent_controller/planning/orchestrator.py`, add the import near the top (after the existing `from agent_controller.planning.manager import Manager`):

```python
from agent_controller.planning.behavior import BestOfNPlanner
```

Then in `_run`, replace line 65:

```python
        plan = self.manager.plan(task, self._perceive())
```

with:

```python
        if settings.planning_bon_enabled:
            plan = BestOfNPlanner(self.manager).plan(task, self._perceive())
        else:
            plan = self.manager.plan(task, self._perceive())
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_planning_orchestrator.py -v`
Expected: PASS (all existing 6 tests + 2 new tests green)

- [ ] **Step 6: Commit**

```bash
git add src/agent_controller/planning/orchestrator.py tests/test_planning_orchestrator.py
git commit -m "feat(planning): route initial plan through Best-of-N when enabled"
```

---

## Task 7: Documentation

**Files:**
- Modify: `CLAUDE.md` (planning section)
- Modify: `README.md` (config table)
- Modify: `.env.example` (knobs)

- [ ] **Step 1: Update `.env.example`**

Find the planning block in `.env.example` (the `PLANNING_*` lines) and append after `PLANNING_REPLAN`:

```bash
# Phase 4: plan-level Behavior Best-of-N (opt-in; adds N-1 LLM calls per task)
PLANNING_BON_ENABLED=false
PLANNING_BON_N=3
PLANNING_BON_TEMPERATURE=0.7
PLANNING_JUDGE_MODEL=            # "" → planning model → llm model
```

- [ ] **Step 2: Update `README.md`**

In the configuration table in `README.md`, add four rows alongside the existing `PLANNING_*` entries:

```markdown
| `PLANNING_BON_ENABLED` | `false` | 计划级 Behavior Best-of-N（仅首次规划，默认关）|
| `PLANNING_BON_N` | `3` | 采样的候选计划数 |
| `PLANNING_BON_TEMPERATURE` | `0.7` | 候选多样性采样温度 |
| `PLANNING_JUDGE_MODEL` | `""` | 评审模型，回退 planning model → llm model |
```

- [ ] **Step 3: Update `CLAUDE.md`**

In `CLAUDE.md`, find the hierarchical-planning bullet (the one ending `（Phase 2–4：Mixture-of-Grounding、经验+反思、Behavior Best-of-N —— 尚未实现。）` — note Phases 2 and 3 are now implemented, so it should currently read about Phase 4 only). Append a new bullet after the planning paragraph:

```markdown
- **Behavior Best-of-N（Phase 4，计划级，默认关）.** `planning/behavior.py::BestOfNPlanner` 在 `planning_bon_enabled`（默认 `false`，因为多花 N−1 次 LLM 调用）开启时，**仅对首次规划**采样 `planning_bon_n` 个候选计划（同一 Manager prompt、`planning_bon_temperature` 非零温度），按子任务目标元组结构去重；≥2 个互异候选时由 `planning/judge.py::Judge.select` 一次 listwise LLM 调用排名选最优（返回 `JudgeResult(best_index, reason)`，索引强制 clamp 进 `[0, N-1]`），否则跳过评审直接用唯一候选。Manager 仅新增可选 `temperature` 形参（`None` 时与旧行为逐字节一致），replan 保持单次不接入。`Orchestrator._run` 据 `planning_bon_enabled` 选 `BestOfNPlanner` 或直连 `Manager`；任何失败都退回 `candidates[0]`（= 今日单计划行为），`Orchestrator.run` 的 try/except 再兜底为扁平 `agent.run`。受 `planning_bon_enabled`/`planning_bon_n`/`planning_bon_temperature`/`planning_judge_model` 控制，全程 best-effort，绝不拖垮主任务。这是真实 Agent-S3 bBoN（N 次完整 rollout + 行为叙事评判，需环境快照回滚）在**不可重置的实时桌面**上的改写——只在规划期做选择（纯生成 + 评判、零副作用），不执行 N 次破坏性 rollout。`grounding`/`memory`/`recovery`/`planning` 四相位至此全部落地。
```

Also update the existing planning bullet's trailing parenthetical from "（Phase 2–4：… 尚未实现。）" to note Phase 4 is now implemented (drop "Behavior Best-of-N" from the unimplemented list — the whole roadmap is now done).

- [ ] **Step 4: Commit**

```bash
git add CLAUDE.md README.md .env.example
git commit -m "docs(planning): document Phase 4 Behavior Best-of-N"
```

---

## Final Verification

- [ ] **Step 1: Run the Phase 4 test files**

Run: `pytest tests/test_planning_judge.py tests/test_planning_behavior.py -q`
Expected: all pass (13 tests)

- [ ] **Step 2: Run the touched planning + config tests**

Run: `pytest tests/test_planning_manager.py tests/test_planning_orchestrator.py tests/test_config.py -q`
Expected: all pass

- [ ] **Step 3: Full regression (skip the known-hanging host test)**

Run: `pytest -m "not integration" --ignore=tests/test_mcp_host.py -q`
Expected: all pass, no regressions. (`test_mcp_host.py` is excluded only because it spawns a blocking subprocess unrelated to this change; run it separately if desired.)

- [ ] **Step 4: Finish the branch**

Use superpowers:finishing-a-development-branch.

---

## Self-Review Notes (author checklist — already applied)

- **Spec coverage:** JudgeResult (Task 2) ✓, Judge (Task 4) ✓, Manager temperature seam (Task 3) ✓, BestOfNPlanner (Task 5) ✓, Orchestrator routing (Task 6) ✓, config 4 knobs (Task 1) ✓, docs (Task 7) ✓, testing matrix (each test file mirrors the spec's Testing section) ✓.
- **Back-compat trap:** `_complete` stays 2-arg on the default path; existing `lambda prompt, system` stubs unaffected (Task 3 Step 3 + test in Step 1).
- **MagicMock-truthy trap:** `_patch_orch_settings` explicitly sets `planning_bon_enabled = False` (Task 6 Step 3) so the existing 6 orchestrator tests keep using the Manager path.
- **Type consistency:** `JudgeResult(best_index, reason)`, `Judge.select(task, candidates, observation)`, `BestOfNPlanner(manager, judge, n, temperature).plan(task, observation)`, `Manager.plan(task, observation, temperature=None)` — names identical across all tasks and tests.
- **No placeholders:** every code step shows full code; every run step shows the exact command + expected result.
```