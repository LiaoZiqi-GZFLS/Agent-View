# Phase 4: Behavior Best-of-N — Design Spec

**Date:** 2026-06-25
**Status:** Approved (pending user review)
**Predecessors:** Phase 1 (Hierarchical Planning), Phase 2 (Mixture-of-Grounding), Phase 3 (Experience Memory + Reflection) — all merged to `main`.

## Goal

Add **Plan-level Behavior Best-of-N (bBoN)** to the planning layer: for the
*initial* task plan only, generate N candidate subtask decompositions and use a
single listwise LLM judge to select the best one against the current screen,
before any action is taken. Faithful to Agent-S3's bBoN idea, adapted to a
**live desktop that cannot be reset** — selection happens at planning time
(pure generation + judging, zero side effects), not by executing N destructive
rollouts.

## Motivation & Constraint

Agent-S3's true bBoN runs N full task rollouts, converts each to a behavior
narrative, and a judge picks the best. That assumes the environment can be
reset between rollouts (VM snapshots). Agent-Controller drives a *live* desktop
where actions are irreversible (files saved, messages sent), so N destructive
rollouts are unsafe.

**Resolution:** apply Best-of-N at the **plan** granularity. The Manager already
produces a single plan; we instead sample N candidate plans and judge them
*before* execution. This is the highest-leverage decision point, costs only
N−1 extra LLM calls, requires no sandbox, and slots into the one existing
`Orchestrator` seam.

## Scope (decided)

- **Granularity:** Plan-level Bo-N (not action-level, not full-trajectory).
- **Range:** Initial plan only. Replan stays single-shot (it already has
  progress context; marginal benefit is low and cost would multiply by subtask
  count).
- **Judge:** Listwise — one LLM call ranks all N candidates and returns the
  winner. (Not pairwise tournament, not independent scoring.)
- **Diversity:** Same Manager prompt sampled N times at non-zero temperature.
  No prompt-persona variation in this phase.
- **Default:** `planning_bon_enabled = false` (opt-in; it adds N−1 LLM calls
  per task, unlike the cheaper Phase 2/3 features that default on).

Explicitly **out of scope** (deferred): action-level Bo-N, true trajectory
rollouts with snapshots/sandbox, parallel/threaded candidate generation,
generic granularity-agnostic Bo-N utility, Bo-N on replan.

## Architecture

Phase 4 lives in `planning/`, a thin layer **above** the existing `Manager`.
Four small units, each with one responsibility (mirroring how `grounding/`
split experts/router):

```
task + initial observation
  → BestOfNPlanner.plan
      → Manager.plan(task, obs, temperature=T)  ×N   → candidates: List[Plan]
      → (if ≥2 distinct) Judge.select(task, candidates, obs) → JudgeResult(best_index, reason)
  → chosen Plan
  → Orchestrator loop (execute subtask → replan single-shot → … unchanged)
```

Bo-N can only improve or equal today's single-plan choice; every failure mode
degrades to `candidates[0]`, which equals the current behavior.

## Components

### 1. `planning/models.py` — add `JudgeResult`

```python
@dataclass
class JudgeResult:
    best_index: int = 0    # index into the candidate list; always valid (clamped)
    reason: str = ""       # judge's short rationale (for logging/markup)
```

Ephemeral — no `to_dict`/`from_dict` (consistent with the other planning
models, which do not persist).

### 2. `planning/judge.py::Judge` — pure scoring role

- `__init__(self, model="", api_key=None, base_url="")` — resolves
  `model or settings.planning_judge_model or settings.planning_model or
  settings.llm_model`; reads `llm_api_key` / `llm_base_url` like `Manager`.
- `select(self, task: str, candidates: List[Plan], observation: str) -> JudgeResult`
  - Builds a listwise prompt: the task, each candidate rendered as its ordered
    subtask goals (numbered `0..N-1`), and the current screen markup.
  - One `self._complete(prompt, system)` round-trip.
  - Parses `{"best": <int>, "reason": "..."}` defensively (first `{`…last `}` →
    `json.loads`; coerce `best` to int; clamp to `[0, len(candidates)-1]`).
  - Never raises. On empty candidates returns `JudgeResult(0, "")`. On any
    LLM/parse failure returns `JudgeResult(best_index=0, reason="<fallback>")`.
- `_complete(self, prompt, system) -> str` — one `litellm.completion`; overridable in tests.

System prompt (Chinese, matching project style): instruct the judge to pick the
plan most likely to accomplish the task on the shown screen, preferring correct,
concrete, well-ordered decompositions, and to **return only**
`{"best": <index>, "reason": "<one sentence>"}`.

### 3. `planning/behavior.py::BestOfNPlanner` — pure orchestration role

- `__init__(self, manager: Manager, judge: Optional[Judge] = None, n: Optional[int] = None, temperature: Optional[float] = None)`
  - `self.n = n if n is not None else settings.planning_bon_n`
  - `self.temperature = temperature if temperature is not None else settings.planning_bon_temperature`
  - `self.judge = judge or Judge()`
- `plan(self, task: str, observation: str) -> Plan`
  1. Generate up to `self.n` candidates by calling
     `self.manager.plan(task, observation, temperature=self.temperature)`
     `n` times. Each call already never raises.
  2. Deduplicate by a structural key (tuple of subtask goals). If `≤1` distinct
     candidate remains, return it directly — **skip the judge** (no wasted call).
  3. Otherwise call `self.judge.select(task, distinct_candidates, observation)`
     and return `distinct_candidates[result.best_index]`.
  - Never raises. Any unexpected error → return the first generated candidate.
  - Logs the chosen index + reason at INFO for traceability.

### 4. `planning/manager.py` — minimal change: optional `temperature`

- `plan(self, task, observation, temperature: Optional[float] = None) -> Plan`
  — thread `temperature` into `_complete`. Default `None` ⇒ identical current
  behavior.
- `_complete(self, prompt, system, temperature: Optional[float] = None) -> str`
  — pass `temperature=temperature` to `litellm.completion` only when not `None`
  (so the default call is byte-for-byte unchanged).
- `replan(...)` unchanged.

### 5. `planning/orchestrator.py` — route initial plan through Bo-N when enabled

In `_run`, replace the single initial-plan line:

```python
if settings.planning_bon_enabled:
    plan = BestOfNPlanner(self.manager).plan(task, self._perceive())
else:
    plan = self.manager.plan(task, self._perceive())
```

Replan loop unchanged. The existing `Orchestrator.run` try/except already
degrades any planning bug to a flat `agent.run(task)`.

## Config

New fields in `agent_controller.config.settings` (and `.env.example` /
`README.md`):

| Knob | Type | Default | Meaning |
|---|---|---|---|
| `planning_bon_enabled` | bool | `false` | Master switch for plan-level Best-of-N. |
| `planning_bon_n` | int | `3` | Number of candidate plans to sample. |
| `planning_bon_temperature` | float | `0.7` | Sampling temperature for candidate diversity. |
| `planning_judge_model` | str | `""` | Judge model; falls back to `planning_model` → `llm_model`. |

## Error Handling (best-effort chain)

- `Manager.plan` already never raises — a failed sample degrades to
  `[Subtask(task)]`, still a valid candidate.
- `<2` distinct candidates → judge skipped, single candidate returned.
- `Judge.select` never raises → `best_index=0` on failure.
- `BestOfNPlanner.plan` never raises → worst case `candidates[0]`.
- `Orchestrator.run` already falls back to flat `agent.run` on any exception.

Net invariant: **enabling Bo-N never makes a task un-runnable**; the worst case
equals today's single-plan behavior.

## Testing

All tests inject `_complete` (or mock `Manager`/`Judge`) — no network, no real
models.

- `tests/test_planning_judge.py`
  - listwise parse selects the correct index from
    `{"best": 1, "reason": "..."}`.
  - invalid JSON → `best_index == 0`.
  - out-of-range `best` (e.g. `5` with 3 candidates) → clamped to `2`.
  - empty candidate list → `JudgeResult(0, "")`, no crash.
- `tests/test_planning_behavior.py`
  - 3 distinct candidates + mock judge → index 1 ⇒ returns candidate 1.
  - all-identical candidates ⇒ judge **not** called (spy), returns first.
  - judge raises/fails ⇒ returns `candidates[0]`.
  - `n=1` ⇒ single candidate, judge not called.
  - asserts `Manager.plan` is called with `temperature=<configured>`.
- `tests/test_planning_manager.py` (extend)
  - `plan(temperature=0.7)` passes temperature into `_complete`.
  - default `plan(...)` call omits temperature (back-compat — assert
    `_complete` receives `None`/no temperature kwarg).
- `tests/test_planning_orchestrator.py` (extend)
  - `planning_bon_enabled=True` ⇒ initial plan routed through `BestOfNPlanner`
    (patch/spy on `BestOfNPlanner`).
  - `planning_bon_enabled=False` ⇒ `manager.plan` used directly.
  - replan single-shot in both cases.
- `tests/test_config.py` (extend) — new field defaults.

Run:
```bash
pytest tests/test_planning_judge.py tests/test_planning_behavior.py -q
pytest tests/test_planning_manager.py tests/test_planning_orchestrator.py tests/test_config.py -q
pytest -m "not integration" -q   # full regression
```

## Docs

- `CLAUDE.md` — add a Phase 4 bullet under the hierarchical-planning section
  describing plan-level Bo-N (initial plan only, listwise judge, default off);
  update the "Phase 2–4 … 尚未实现" note to mark Phase 4 implemented.
- `README.md` / `.env.example` — document the four new config knobs.

## Reused Existing Code

- `Manager` (generation), `Plan`/`Subtask` (models), `Orchestrator` loop —
  unchanged except the documented seams.
- Best-effort/gated conventions and the `Orchestrator.run` fallback from
  Phase 1.
- `litellm.completion` plumbing and the `_complete`-overridable test pattern
  from `Manager`.

## Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Extra LLM cost (N× initial planning) | Default off; `planning_bon_n` configurable; replan excluded. |
| Low diversity at low temperature ⇒ identical candidates | Dedup + skip-judge short-circuit; no wasted judge call. |
| Judge returns garbage index | Index coerced + clamped to valid range; fallback to 0. |
| Judge/generation LLM failure | Every layer degrades to `candidates[0]` = current behavior. |
| Provider rejects `temperature` kwarg | Manager passes it only when not `None`; a provider error in a sample still degrades that sample to `[Subtask(task)]`. |
```