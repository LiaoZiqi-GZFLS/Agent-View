# Hierarchical Planning (Manager/Worker) — Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a gated, best-effort hierarchical-planning orchestration layer that decomposes a task into ordered subtasks, executes each by reusing the existing `CodeAgent` as a Worker, and replans the remaining subtasks after each one (Agent-S2 Proactive Hierarchical Planning).

**Architecture:** A new `planning/` package parallel to `memory/` and `recovery/`, containing `models.py` (Subtask/Plan/SubtaskOutcome dataclasses), `manager.py` (LLM planning role: `plan`/`replan`), `worker.py` (wraps the CodeAgent, runs one subtask via `agent.run(..., reset=True)`), and `orchestrator.py` (the plan→execute→replan loop). `memory/runner.py` gains one branch routing to the Orchestrator when `settings.planning_enabled` is on (the new default). Every failure degrades to today's flat `agent.run(task)`.

**Tech Stack:** Python 3.13, pydantic-settings, litellm, smolagents `CodeAgent`, pytest. Defensive JSON parsing mirrors `agent/vision.py`.

---

## Source spec

`docs/superpowers/specs/2026-06-24-hierarchical-planning-phase1-design.md` — read it before starting if you need full design rationale. This plan implements that spec exactly.

## Critical pre-existing-test note

`tests/test_memory_runner.py` has a `_patch_settings` helper that replaces `agent_controller.memory.runner.settings` with a `MagicMock`. A `MagicMock` attribute reads as **truthy**, so once `planning_enabled` defaults to `True`, every one of those 9 tests would route into the Orchestrator and attempt a real LLM call. **Task 7 fixes this** by pinning `st.planning_enabled = False` in that helper. Do not skip Task 7.

## Conventions to follow (from the codebase)

- Best-effort/gated layer: every feature has an enable flag and **never raises into the running task**. Catch broadly, log a warning, degrade.
- Heavy/optional imports stay lazy where they could fail (perception inside functions).
- Dataclasses in the style of `memory/models.py`.
- Tests inject fakes and drive deterministically — no real screen, no real LLM. Follow `tests/test_memory_runner.py` patterns (`patch(...).start()` + `patch.stopall()` in `finally`).
- Chinese user-facing strings are the norm in this codebase; match the existing tone in prompts/result strings.

---

## Task 1: Planning data models

**Files:**
- Create: `src/agent_controller/planning/__init__.py`
- Create: `src/agent_controller/planning/models.py`
- Test: `tests/test_planning_models.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_planning_models.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_planning_models.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'agent_controller.planning'`

- [ ] **Step 3: Create the package init**

Create `src/agent_controller/planning/__init__.py`:

```python
"""Hierarchical planning (Agent-S Manager/Worker), Phase 1.

A gated, best-effort orchestration layer that decomposes a task into ordered
subtasks, executes each by reusing the existing CodeAgent as a Worker, and
replans the remaining subtasks after each one. Off (planning_enabled=False)
restores today's flat agent.run loop byte-for-byte.
"""

from agent_controller.planning.models import Plan, Subtask, SubtaskOutcome

__all__ = ["Plan", "Subtask", "SubtaskOutcome"]
```

- [ ] **Step 4: Write the models**

Create `src/agent_controller/planning/models.py`:

```python
"""Data models for hierarchical planning (Manager/Worker).

A Plan is the ordered list of Subtasks the Manager decomposed a task into; the
Worker executes one at a time and the Orchestrator threads outcomes back to the
Manager for replanning. Nothing here persists in Phase 1, so no to_dict/from_dict
is needed (contrast memory/models.py).

`status` is the source of truth ("pending" | "done" | "failed"); `done` is a
convenience mirror of status == "done" kept for readability. The orchestrator
sets both together.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Subtask:
    goal: str                          # "打开计算器" — what to accomplish
    context: str = ""                  # Manager's per-subtask hints (Agent-S C_{s_i})
    done: bool = False                 # mirror of status == "done"
    status: str = "pending"            # "pending" | "done" | "failed"


@dataclass
class Plan:
    subtasks: List[Subtask] = field(default_factory=list)

    def next_pending(self) -> Optional[Subtask]:
        """First subtask still pending (not done, not failed), or None."""
        for s in self.subtasks:
            if s.status == "pending":
                return s
        return None

    def remaining(self) -> List[Subtask]:
        """All still-pending subtasks."""
        return [s for s in self.subtasks if s.status == "pending"]

    def completed(self) -> List[Subtask]:
        """All successfully completed subtasks."""
        return [s for s in self.subtasks if s.status == "done"]


@dataclass
class SubtaskOutcome:
    subtask: Subtask
    result: str = ""                   # Worker's final_answer text (or error text)
    error: bool = False                # True if agent.run raised / signaled failure
    observation_changed: bool = False  # did the screen change during the subtask?
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_planning_models.py -q`
Expected: PASS (6 passed)

- [ ] **Step 6: Commit**

```bash
git add src/agent_controller/planning/__init__.py src/agent_controller/planning/models.py tests/test_planning_models.py
git commit -m "feat(planning): add Subtask/Plan/SubtaskOutcome data models

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 2: Subtask parser (`parse_subtasks`)

The Manager's reply is parsed by a standalone, tolerant function. Build and test it before the Manager so the parsing contract is locked first.

**Files:**
- Create: `src/agent_controller/planning/manager.py` (parser only in this task)
- Test: `tests/test_planning_manager.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_planning_manager.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_planning_manager.py -q`
Expected: FAIL — `ModuleNotFoundError` / `cannot import name 'parse_subtasks'`

- [ ] **Step 3: Write the parser**

Create `src/agent_controller/planning/manager.py` with this content (the Manager class is added in Task 3):

```python
"""Manager: the planning role.

Decomposes a task into ordered subtasks and replans the remaining ones after
each execution. One LLM call per (re)plan, parsed defensively — never raises;
degrades to a single whole-task subtask (plan) or keeps the remaining list
(replan).
"""

import json
import logging
from typing import List

from agent_controller.planning.models import Subtask

logger = logging.getLogger(__name__)


def parse_subtasks(raw: str) -> List[Subtask]:
    """Parse an LLM reply into a list of Subtasks. Tolerant and total.

    Strategy: extract the first '[' through the last ']' and json.loads it. If
    that yields a list, coerce each element (dict with a "goal", or a bare
    string) into a Subtask and return — including an empty list for "[]".
    Otherwise fall back to one Subtask per non-empty line. Never raises.
    """
    text = (raw or "").strip()
    if not text:
        return []

    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        snippet = text[start : end + 1]
        try:
            data = json.loads(snippet)
        except Exception:  # noqa: BLE001 - malformed JSON degrades to line parsing
            data = None
        if isinstance(data, list):
            subs: List[Subtask] = []
            for item in data:
                if isinstance(item, dict):
                    goal = str(item.get("goal", "")).strip()
                    if goal:
                        subs.append(
                            Subtask(goal=goal, context=str(item.get("context", "")).strip())
                        )
                elif isinstance(item, str) and item.strip():
                    subs.append(Subtask(goal=item.strip()))
            # A parsed list (even empty) is authoritative — do not fall through.
            return subs

    # Fallback: one subtask per non-empty line.
    lines = [ln.strip(" -*\t") for ln in text.splitlines()]
    return [Subtask(goal=ln) for ln in lines if ln]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_planning_manager.py -q`
Expected: PASS (8 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/planning/manager.py tests/test_planning_manager.py
git commit -m "feat(planning): add tolerant parse_subtasks for Manager replies

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 3: Manager (`plan` / `replan`)

**Files:**
- Modify: `src/agent_controller/planning/manager.py` (append the `Manager` class + prompts)
- Test: `tests/test_planning_manager.py` (append)

- [ ] **Step 1: Write the failing test (append to `tests/test_planning_manager.py`)**

Add these imports at the top of the file (extend the existing import line):

```python
from agent_controller.planning.manager import Manager, parse_subtasks
from agent_controller.planning.models import Plan, Subtask, SubtaskOutcome
```

Append these tests:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_planning_manager.py -q`
Expected: FAIL — `cannot import name 'Manager'`

- [ ] **Step 3: Append the Manager class to `src/agent_controller/planning/manager.py`**

Add these imports to the **top** of the file (next to the existing `import json` / `logging`):

```python
import litellm

from agent_controller.config import settings
from agent_controller.planning.models import Plan, Subtask, SubtaskOutcome
```

(Keep the existing `from agent_controller.planning.models import Subtask` — or replace it with the combined import above. The file must import `Plan`, `Subtask`, `SubtaskOutcome`.)

Append at the end of the file:

```python
_PLAN_SYS = (
    "你是一个桌面自动化任务的规划器。把用户任务拆解为有序、具体、可独立执行的子任务。"
    "只输出一个 JSON 数组，每个元素形如 "
    '{"goal": "子任务目标", "context": "执行提示(可选)"}，不要输出多余文字。'
    "子任务粒度适中：每个对应一个明确阶段（如打开某应用、在某界面输入、点击某按钮）。"
)


class Manager:
    """LLM planning role. Pure planning — knows nothing about tools or clicking."""

    def __init__(self, model: str = "", api_key=None, base_url: str = ""):
        self.model = model or settings.planning_model or settings.llm_model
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

    def plan(self, task: str, observation: str) -> Plan:
        prompt = (
            f"用户任务：{task}\n\n"
            f"当前屏幕：\n{observation}\n\n"
            "请把任务拆解为有序子任务。"
        )
        try:
            subs = parse_subtasks(self._complete(prompt, _PLAN_SYS))
        except Exception:  # noqa: BLE001 - planning must never break the run
            logger.warning("Manager.plan failed; falling back to single subtask", exc_info=True)
            subs = []
        if not subs:
            subs = [Subtask(goal=task)]
        return Plan(subtasks=subs)

    def replan(
        self,
        task: str,
        completed: List["Subtask"],
        remaining: List["Subtask"],
        observation: str,
        last_outcome: "SubtaskOutcome",
    ) -> Plan:
        done_str = "；".join(s.goal for s in completed) or "（无）"
        remaining_str = "；".join(s.goal for s in remaining) or "（无）"
        last_goal = last_outcome.subtask.goal if last_outcome else "（无）"
        status = "失败" if (last_outcome and last_outcome.error) else "成功"
        changed = (
            "屏幕已变化"
            if (last_outcome and last_outcome.observation_changed)
            else "屏幕未明显变化"
        )
        result_text = last_outcome.result if last_outcome else ""
        prompt = (
            f"用户任务：{task}\n"
            f"已完成子任务：{done_str}\n"
            f"刚执行子任务：{last_goal}（{status}，{changed}）\n"
            f"执行返回：{result_text}\n"
            f"原计划剩余子任务：{remaining_str}\n\n"
            f"当前屏幕：\n{observation}\n\n"
            "请根据当前进展给出**剩余还需要做的**子任务列表（JSON 数组）。"
            "若任务已全部完成，返回空数组 []。"
        )
        try:
            subs = parse_subtasks(self._complete(prompt, _PLAN_SYS))
        except Exception:  # noqa: BLE001 - keep the known remaining list on failure
            logger.warning("Manager.replan failed; keeping remaining plan", exc_info=True)
            subs = [Subtask(goal=s.goal, context=s.context) for s in remaining]
        return Plan(subtasks=subs)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_planning_manager.py -q`
Expected: PASS (14 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/planning/manager.py tests/test_planning_manager.py
git commit -m "feat(planning): add Manager plan/replan LLM planning role

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 4: Worker (wraps the CodeAgent)

**Files:**
- Create: `src/agent_controller/planning/worker.py`
- Test: `tests/test_planning_worker.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_planning_worker.py`:

```python
from agent_controller.planning.models import Subtask
from agent_controller.planning.worker import Worker, build_worker_prompt


class _FakeAgent:
    def __init__(self, result="done", raises=False):
        self._result = result
        self._raises = raises
        self.calls = []

    def run(self, prompt, reset=False):
        self.calls.append({"prompt": prompt, "reset": reset})
        if self._raises:
            raise RuntimeError("agent blew up")
        return self._result


def test_build_worker_prompt_includes_goal_and_context():
    sub = Subtask(goal="打开计算器", context="用开始菜单")
    prompt = build_worker_prompt(sub)
    assert "打开计算器" in prompt
    assert "用开始菜单" in prompt


def test_build_worker_prompt_explicit_context_overrides():
    sub = Subtask(goal="g", context="sub-ctx")
    prompt = build_worker_prompt(sub, context="explicit-ctx")
    assert "explicit-ctx" in prompt
    assert "sub-ctx" not in prompt


def test_worker_run_success_returns_outcome():
    agent = _FakeAgent(result="42")
    sub = Subtask(goal="g")
    outcome = Worker(agent).run(sub)
    assert outcome.error is False
    assert outcome.result == "42"
    assert outcome.subtask is sub


def test_worker_run_passes_reset_true():
    agent = _FakeAgent()
    Worker(agent).run(Subtask(goal="g"))
    assert agent.calls[0]["reset"] is True


def test_worker_run_agent_error_becomes_error_outcome():
    agent = _FakeAgent(raises=True)
    sub = Subtask(goal="g")
    outcome = Worker(agent).run(sub)
    assert outcome.error is True
    assert "agent blew up" in outcome.result
    assert outcome.subtask is sub
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_planning_worker.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'agent_controller.planning.worker'`

- [ ] **Step 3: Write the Worker**

Create `src/agent_controller/planning/worker.py`:

```python
"""Worker: executes ONE subtask by reusing the existing CodeAgent.

Each subtask gets a fresh agent context via reset=True (the isolation Agent-S's
Worker depends on), while the process-global recorder and checkpoint stack
persist (they are module-level singletons, not ContextVars, because smolagents
runs tools in a worker thread). So every subtask's actions still accrue into the
one task trajectory and share stuck-detection. Best-effort: an agent error
becomes SubtaskOutcome(error=True), never propagates.
"""

import logging

from agent_controller.planning.models import Subtask, SubtaskOutcome

logger = logging.getLogger(__name__)


def build_worker_prompt(subtask: Subtask, context: str = "") -> str:
    """Build a focused single-subgoal prompt for the agent."""
    lines = [f"当前子任务目标：{subtask.goal}"]
    ctx = context or subtask.context
    if ctx:
        lines.append(f"补充信息：{ctx}")
    lines.append(
        "请使用可用的桌面与代码工具完成这个子任务，完成后用 final_answer() 简要说明结果。"
    )
    return "\n".join(lines)


class Worker:
    """Pure execution role around a smolagents CodeAgent."""

    def __init__(self, agent):
        self.agent = agent

    def run(self, subtask: Subtask, context: str = "") -> SubtaskOutcome:
        prompt = build_worker_prompt(subtask, context)
        try:
            result = self.agent.run(prompt, reset=True)
            return SubtaskOutcome(subtask=subtask, result=str(result), error=False)
        except Exception as exc:  # noqa: BLE001 - a subtask failure is data, not a crash
            logger.warning("Worker subtask failed: %s", subtask.goal, exc_info=True)
            return SubtaskOutcome(subtask=subtask, result=str(exc), error=True)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_planning_worker.py -q`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/planning/worker.py tests/test_planning_worker.py
git commit -m "feat(planning): add Worker that runs one subtask via CodeAgent

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 5: Configuration flags

Add the planning settings **before** the Orchestrator task, because the Orchestrator reads them.

**Files:**
- Modify: `src/agent_controller/config.py`
- Test: `tests/test_config_planning.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_config_planning.py`:

```python
from agent_controller.config import Settings


def test_planning_defaults():
    s = Settings()
    assert s.planning_enabled is True          # on by default
    assert s.planning_model == ""
    assert s.planning_max_subtasks == 20
    assert s.planning_max_failures == 3
    assert s.planning_replan is True


def test_planning_env_override(monkeypatch):
    monkeypatch.setenv("PLANNING_ENABLED", "false")
    monkeypatch.setenv("PLANNING_MAX_SUBTASKS", "5")
    s = Settings()
    assert s.planning_enabled is False
    assert s.planning_max_subtasks == 5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config_planning.py -q`
Expected: FAIL — `AttributeError: 'Settings' object has no attribute 'planning_enabled'`

- [ ] **Step 3: Add the config block**

In `src/agent_controller/config.py`, insert this block immediately **after** the recovery block (after line 63, `recovery_stuck_threshold: int = 2`) and before the `# Code execution` block:

```python
    # Hierarchical planning (Agent-S Manager/Worker; Phase 1). On by default;
    # planning_enabled=False restores today's flat agent.run loop.
    planning_enabled: bool = True           # on by default; False → flat loop escape hatch
    planning_model: str = ""                # "" → use llm_model
    planning_max_subtasks: int = 20         # hard loop ceiling
    planning_max_failures: int = 3          # consecutive subtask failures → abort
    planning_replan: bool = True            # PHP; false = plan-once
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_config_planning.py -q`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/config.py tests/test_config_planning.py
git commit -m "feat(planning): add planning_* settings (on by default)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 6: Orchestrator (the plan→execute→replan loop)

**Files:**
- Create: `src/agent_controller/planning/orchestrator.py`
- Test: `tests/test_planning_orchestrator.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_planning_orchestrator.py`:

```python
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
        # plan() is called inside _run (wrapped), so the boom triggers the fallback.
        result = orch.run("task")
        assert result == "flat-result"
        assert agent.calls == ["task"]
    finally:
        patch.stopall()
```

> Note on `test_unexpected_error_falls_back_to_flat_run`: `Manager.plan` in production never raises (it catches internally), but the Orchestrator must still be defensive against any unexpected error in the loop. A `_BoomManager` whose `plan` raises exercises the outer `run()` try/except fallback.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_planning_orchestrator.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'agent_controller.planning.orchestrator'`

- [ ] **Step 3: Write the Orchestrator**

Create `src/agent_controller/planning/orchestrator.py`:

```python
"""Orchestrator: the plan→execute→replan control loop (Agent-S2 PHP).

Wraps a CodeAgent. When planning is enabled, run_task delegates here instead of
calling agent.run directly. Best-effort and bounded: any unexpected error
degrades to a plain agent.run(task), so a planning bug can never make a task
un-runnable. Reads planning_* knobs from settings.
"""

import logging
from typing import Callable, List, Optional

from agent_controller.agent.verify import classify_change
from agent_controller.config import settings
from agent_controller.planning.manager import Manager
from agent_controller.planning.models import Subtask
from agent_controller.planning.worker import Worker

logger = logging.getLogger(__name__)


def _safe_perceive() -> str:
    """perceive_screen, lazily imported, best-effort."""
    try:
        from agent_controller.perception import perceive_screen

        return perceive_screen()
    except Exception:  # noqa: BLE001
        logger.warning("perceive_screen failed in orchestrator", exc_info=True)
        return ""


def _safe_capture():
    """_capture_screen, lazily imported, best-effort (None on failure)."""
    try:
        from agent_controller.perception import _capture_screen

        return _capture_screen()
    except Exception:  # noqa: BLE001
        return None


class Orchestrator:
    def __init__(
        self,
        agent,
        manager: Optional[Manager] = None,
        worker: Optional[Worker] = None,
        perceive: Optional[Callable[[], str]] = None,
        capture: Optional[Callable[[], object]] = None,
    ):
        self.agent = agent
        self.manager = manager or Manager()
        self.worker = worker or Worker(agent)
        self._perceive = perceive or _safe_perceive
        self._capture = capture or _safe_capture

    def run(self, task: str) -> str:
        try:
            return self._run(task)
        except Exception:  # noqa: BLE001 - a planning bug must never break the task
            logger.warning("Orchestrator failed; falling back to flat run", exc_info=True)
            return self.agent.run(task)

    def _run(self, task: str) -> str:
        plan = self.manager.plan(task, self._perceive())
        completed: List[Subtask] = []
        failures = 0
        guard = 0
        while guard < settings.planning_max_subtasks:
            guard += 1
            sub = plan.next_pending()
            if sub is None:
                return self._final(task, completed, "all subtasks done")

            before = self._capture()
            outcome = self.worker.run(sub, sub.context)
            after = self._capture()
            outcome.observation_changed = classify_change(before, after) == "changed"

            if outcome.error:
                sub.status = "failed"
                failures += 1
                if failures >= settings.planning_max_failures:
                    return self._final(task, completed, "max failures reached")
            else:
                sub.status = "done"
                sub.done = True
                failures = 0
                completed.append(sub)

            if settings.planning_replan:
                plan = self.manager.replan(
                    task, completed, plan.remaining(), self._perceive(), outcome
                )
            # else: keep the plan; next_pending advances since sub is no longer pending.

        return self._final(task, completed, "max subtasks reached")

    def _final(self, task: str, completed: List[Subtask], reason: str) -> str:
        done = "；".join(s.goal for s in completed) or "（无）"
        return f"任务「{task}」结束（{reason}）。已完成子任务：{done}"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_planning_orchestrator.py -q`
Expected: PASS (6 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/planning/orchestrator.py tests/test_planning_orchestrator.py
git commit -m "feat(planning): add Orchestrator plan/execute/replan loop

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 7: Fix `test_memory_runner.py` for the new default

The new `planning_enabled=True` default would route the existing memory-runner tests into the Orchestrator (a real LLM call) because `_patch_settings` uses a `MagicMock` whose attributes read truthy. Pin it off in that helper. This is a **test-only** change and must precede Task 8.

**Files:**
- Modify: `tests/test_memory_runner.py`

- [ ] **Step 1: Read the current helper**

Run: `pytest tests/test_memory_runner.py -q`
Expected: PASS today (baseline before any runner change). Confirm green.

- [ ] **Step 2: Update `_patch_settings`**

In `tests/test_memory_runner.py`, find the `_patch_settings` helper. It currently looks like:

```python
def _patch_settings(tmp_path, enabled=True, recovery=False):
    st = patch("agent_controller.memory.runner.settings").start()
    st.memory_enabled = enabled
    st.memory_path = str(tmp_path / "m.json")
    st.recovery_enabled = recovery
    st.recovery_stuck_threshold = 2
    return st
```

Replace it with (add a `planning` parameter defaulting to `False`, and set the attribute):

```python
def _patch_settings(tmp_path, enabled=True, recovery=False, planning=False):
    st = patch("agent_controller.memory.runner.settings").start()
    st.memory_enabled = enabled
    st.memory_path = str(tmp_path / "m.json")
    st.recovery_enabled = recovery
    st.recovery_stuck_threshold = 2
    st.planning_enabled = planning  # keep memory/recovery tests on the flat path
    return st
```

> If the exact signature/body differs from the snippet above, preserve the existing lines and only **add** `st.planning_enabled = planning` plus the `planning=False` parameter. Do not change memory/recovery assertions.

- [ ] **Step 3: Run the memory-runner tests**

Run: `pytest tests/test_memory_runner.py -q`
Expected: PASS (same count as the baseline in Step 1) — still on the flat path, unaffected by planning.

- [ ] **Step 4: Commit**

```bash
git add tests/test_memory_runner.py
git commit -m "test(memory): pin planning_enabled=False in runner test helper

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 8: Integrate the Orchestrator into `run_task`

**Files:**
- Modify: `src/agent_controller/memory/runner.py`
- Test: `tests/test_planning_runner.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_planning_runner.py`:

```python
from unittest.mock import patch

from agent_controller.memory.runner import run_task


class _Agent:
    def __init__(self, result="flat"):
        self._result = result
        self.calls = 0

    def run(self, task, reset=False):
        self.calls += 1
        return self._result


def _patch_runner_settings(tmp_path, planning):
    st = patch("agent_controller.memory.runner.settings").start()
    st.memory_enabled = False
    st.memory_path = str(tmp_path / "m.json")
    st.recovery_enabled = False
    st.recovery_stuck_threshold = 2
    st.planning_enabled = planning
    return st


def test_planning_on_routes_through_orchestrator(tmp_path):
    _patch_runner_settings(tmp_path, planning=True)
    try:
        with patch("agent_controller.memory.runner.Orchestrator") as MockOrch:
            MockOrch.return_value.run.return_value = "planned"
            agent = _Agent()
            out = run_task(agent, "do it")
            assert out == "planned"
            MockOrch.assert_called_once_with(agent)
            assert agent.calls == 0  # orchestrator handled it, no direct flat run
    finally:
        patch.stopall()


def test_planning_off_uses_flat_run(tmp_path):
    _patch_runner_settings(tmp_path, planning=False)
    try:
        agent = _Agent(result="flat")
        out = run_task(agent, "do it")
        assert out == "flat"
        assert agent.calls == 1
    finally:
        patch.stopall()


def test_all_disabled_bypasses_to_flat_run(tmp_path):
    # memory off + recovery off + planning off → early flat path
    _patch_runner_settings(tmp_path, planning=False)
    try:
        agent = _Agent(result="flat")
        out = run_task(agent, "do it")
        assert out == "flat"
        assert agent.calls == 1
    finally:
        patch.stopall()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_planning_runner.py -q`
Expected: FAIL — `test_planning_on_routes_through_orchestrator` fails because `run_task` does not yet import/use `Orchestrator` (likely `AttributeError`/no patch target, or the agent's flat run is called).

- [ ] **Step 3: Read the current `run_task`**

Open `src/agent_controller/memory/runner.py` and locate `run_task`. It currently:
1. reads `settings.memory_enabled` and `settings.recovery_enabled`,
2. early-returns `agent.run(task)` when both are off,
3. sets up recorder (if memory on) and checkpoint stack (if recovery on),
4. calls `agent.run(task)` inside a `try`,
5. clears recorder/stack in `finally`,
6. persists a non-empty trajectory,
7. returns the result.

- [ ] **Step 4: Add the planning branch**

Add this import near the other top-of-file imports in `runner.py`:

```python
from agent_controller.planning.orchestrator import Orchestrator
```

Change the early-bypass guard so it also accounts for planning. Find the line that reads the flags (something like):

```python
    if not settings.memory_enabled and not settings.recovery_enabled:
        return agent.run(task)
```

Replace it with:

```python
    plan_on = settings.planning_enabled
    if not settings.memory_enabled and not settings.recovery_enabled and not plan_on:
        return agent.run(task)
```

Then change the single execution call inside the `try:` block. Find:

```python
        result = agent.run(task)
```

Replace it with:

```python
        if plan_on:
            result = Orchestrator(agent).run(task)
        else:
            result = agent.run(task)
```

Leave recorder/stack setup, the `finally` clear, and the persist-trajectory logic exactly as they are — the Orchestrator runs inside the same brackets so subtasks accrue into one recorded trajectory.

> If `run_task` reads the flags into local variables (e.g. `mem_on`, `rec_on`) at the top, define `plan_on = settings.planning_enabled` alongside them and reuse it in both the guard and the branch. The key invariants: (1) the all-off guard now includes `not plan_on`; (2) inside the try, planning routes to `Orchestrator(agent).run(task)`.

- [ ] **Step 5: Run the planning-runner tests**

Run: `pytest tests/test_planning_runner.py -q`
Expected: PASS (3 passed)

- [ ] **Step 6: Run the memory-runner tests (regression)**

Run: `pytest tests/test_memory_runner.py -q`
Expected: PASS — unchanged from Task 7 baseline (planning pinned off there).

- [ ] **Step 7: Commit**

```bash
git add src/agent_controller/memory/runner.py tests/test_planning_runner.py
git commit -m "feat(planning): route run_task through Orchestrator when planning enabled

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 9: Documentation

**Files:**
- Modify: `.env.example`
- Modify: `README.md`
- Modify: `CLAUDE.md`

- [ ] **Step 1: Update `.env.example`**

Add a commented block (match the existing comment style; place it near the recovery/memory variables):

```bash
# Hierarchical planning (Agent-S Manager/Worker; Phase 1). On by default.
# Set PLANNING_ENABLED=false to restore the flat single-agent loop.
# PLANNING_ENABLED=true
# PLANNING_MODEL=                 # empty → use LLM_MODEL
# PLANNING_MAX_SUBTASKS=20        # hard loop ceiling
# PLANNING_MAX_FAILURES=3         # consecutive subtask failures → abort
# PLANNING_REPLAN=true            # replan after each subtask (PHP); false = plan-once
```

- [ ] **Step 2: Update `README.md`**

In the configuration table, add rows for the new variables (match the table's existing column format). Example rows:

```
| `PLANNING_ENABLED` | `true` | 分层规划（Manager/Worker）总开关；`false` 回退到扁平单智能体循环 |
| `PLANNING_MODEL` | `` | 规划用模型，空则用 `LLM_MODEL` |
| `PLANNING_MAX_SUBTASKS` | `20` | 子任务循环硬上限 |
| `PLANNING_MAX_FAILURES` | `3` | 连续子任务失败次数上限，达到则中止 |
| `PLANNING_REPLAN` | `true` | 每个子任务后重规划（PHP）；`false` 为一次性规划 |
```

If the README has a roadmap/features section mentioning Agent-S phases, mark hierarchical planning (Phase 1) as implemented. If no such section exists, skip that part — do not invent one.

- [ ] **Step 3: Update `CLAUDE.md`**

In the Architecture section, add `planning/` to the layer list near `memory/` and `recovery/`, and add a "Conventions that matter" bullet. Insert this bullet after the recovery (Level 4 checkpoint) bullet:

```markdown
- **Hierarchical planning (Agent-S Manager/Worker, Phase 1, gated).** `planning/` sits parallel to `memory/`/`recovery/`. `Manager` (manager.py) is the LLM planning role — `plan(task, obs)` / `replan(task, completed, remaining, obs, last_outcome)` each make one LLM call returning a JSON subtask array, parsed by the tolerant `parse_subtasks` (first `[`…last `]` → `json.loads`, else one-subtask-per-line; a valid `[]` stays empty, which `replan` reads as DONE). `Worker` (worker.py) runs ONE subtask via `agent.run(prompt, reset=True)` — fresh agent context per subtask, while the process-global recorder/stack persist so all subtasks accrue into one trajectory. `Orchestrator` (orchestrator.py) owns the bounded plan→execute→replan loop: terminates on DONE (`next_pending()` is None), `planning_max_failures` consecutive failures, or the `planning_max_subtasks` cap; `images_differ`-based `observation_changed` (via `classify_change`) feeds replanning. `run_task` routes to `Orchestrator(agent).run(task)` when `planning_enabled` (default `true`); any orchestrator error degrades to flat `agent.run(task)`. Gated by `planning_enabled`/`planning_model`/`planning_max_subtasks`/`planning_max_failures`/`planning_replan`. Best-effort end to end — never breaks the running task. (Phases 2–4: Mixture-of-Grounding, experience+reflection, Behavior Best-of-N — not yet built.)
```

- [ ] **Step 4: Sanity-check nothing broke**

Run: `pytest -m "not integration" -q`
Expected: PASS — full suite green (no integration weights needed).

- [ ] **Step 5: Commit**

```bash
git add .env.example README.md CLAUDE.md
git commit -m "docs(planning): document hierarchical planning layer and PLANNING_* config

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 10: Full-suite verification

**Files:** none (verification only)

- [ ] **Step 1: Run the planning tests together**

Run: `pytest tests/test_planning_models.py tests/test_planning_manager.py tests/test_planning_worker.py tests/test_planning_orchestrator.py tests/test_planning_runner.py tests/test_config_planning.py -q`
Expected: PASS (all planning tests green)

- [ ] **Step 2: Run the runner regression + whole suite**

Run: `pytest -m "not integration" -q`
Expected: PASS — no regressions across the project.

- [ ] **Step 3: (Optional, manual) Smoke the real path**

Requires `LLM_API_KEY` in `.env`. Run a tiny task and confirm it decomposes:

Run: `python -m agent_controller.cli "打开计算器"`
Expected: the run completes; the result string includes 「结束（…）」with completed subtasks. Set `PLANNING_ENABLED=false` and re-run to confirm the flat path still works.

---

## Out of scope (do not build)

- Mixture-of-Grounding router (Phase 2).
- Self-Evaluator / reflection / narrative+episodic summaries (Phase 3).
- Behavior Best-of-N (Phase 4, possibly dropped).
- Any new action tools or changes to perception/representation/action layers.
- Persisting plans or subtask outcomes to disk.
- Changes to `cli.py` (it already calls `run_task`, which now routes to planning automatically) or `mcp/host.py`.

## Self-review checklist (done while writing this plan)

- **Spec coverage:** models (Task 1), parser (Task 2), Manager (Task 3), Worker (Task 4), config (Task 5), Orchestrator + termination/cost/observation_changed (Task 6), runner integration (Task 8), error degradation (built into each module's try/except + Orchestrator fallback in Task 6), tests (Tasks 1–8), docs (Task 9). The discovered `test_memory_runner.py` landmine is fixed in Task 7. ✓
- **Type consistency:** `Subtask(goal, context, done, status)`, `Plan.next_pending/remaining/completed`, `SubtaskOutcome(subtask, result, error, observation_changed)`, `Manager.plan(task, observation)` / `replan(task, completed, remaining, observation, last_outcome)`, `Worker.run(subtask, context)`, `Orchestrator(agent, manager?, worker?, perceive?, capture?).run(task)` — used identically across tasks. ✓
- **No placeholders:** every code/test step shows full content; commands have expected output. ✓
- **Ordering:** config (Task 5) precedes Orchestrator (Task 6) which reads it; the test-helper fix (Task 7) precedes the runner change (Task 8) that flips the default into effect. ✓
