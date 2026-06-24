# Hierarchical Planning (Manager/Worker) — Phase 1 Design

**Date:** 2026-06-24
**Status:** Approved design, pending implementation plan
**Scope:** Phase 1 of a multi-phase port of Agent-S (simular-ai) concepts into Agent-Controller.

## Background

This is the first of four phases that port Agent-S's architecture into
Agent-Controller. The full target (confirmed with the user) is Agent-S2's
complete architecture plus Agent-S3's Behavior Best-of-N:

1. **Phase 1 (this spec)** — Hierarchical planning: Manager/Worker split with
   replan-after-each-subtask (Agent-S2 "Proactive Hierarchical Planning").
2. **Phase 2** — Mixture-of-Grounding router (formalize the existing
   UIA/visual/OCR/vision grounding sources into routed experts).
3. **Phase 3** — Experience memory + reflection (a Self-Evaluator writes
   narrative + episodic summaries; the planner recalls them).
4. **Phase 4** — Behavior Best-of-N wide scaling. *Deferred:* bBoN runs N agent
   rollouts in parallel, which Agent-S does in disposable OSWorld VMs. This SDK
   drives one real physical desktop, so parallel rollouts on the live screen are
   not possible; Phase 4 requires first solving sequential rollouts on a
   snapshot/restore mechanism, and may be dropped.

Agent-Controller today is a single flat smolagents `CodeAgent` loop (notably
where Agent-S3 itself landed after S2). It already has primitive analogues of
several Agent-S pillars: four grounding sources (UIA + visual detect + OCR +
`look` vision fallback) ≈ a manual Mixture-of-Grounding; trajectory memory
(record-on-success + similarity recall) ≈ episodic memory minus reflection;
checkpoint/restore ≈ reactive recovery. What it lacks — and what Phase 1 adds —
is hierarchical task decomposition with replanning.

## Goal

Add a **gated, best-effort hierarchical-planning orchestration layer** that
decomposes a task into ordered subtasks, executes each subtask by reusing the
existing `CodeAgent` as a Worker, and replans the remaining subtasks after each
one. Hierarchical planning is **on by default** (`planning_enabled=True`);
setting it to `False` restores byte-for-byte today's flat loop as an escape
hatch.

## Architecture

A new `planning/` package, parallel to `memory/` and `recovery/`, gated by
`settings.planning_enabled`:

```
src/agent_controller/planning/
├── __init__.py
├── models.py         # Subtask, Plan, SubtaskOutcome dataclasses
├── manager.py        # Manager: plan() + replan() — LLM planning role
├── worker.py         # Worker: wraps the existing CodeAgent, runs ONE subtask
└── orchestrator.py   # the plan→execute→replan control loop
```

### Data flow (one direction, mirrors Agent-S2 Manager→Worker→replan)

```
run_task(task)                                    [memory/runner.py]
  │  planning_enabled?  no → agent.run(task)      (today's flat path, unchanged)
  │  yes ↓
  └─ Orchestrator(agent).run(task)                [planning/orchestrator.py]
       ├─ obs = perceive_screen()                 (reuse perception hub)
       ├─ plan = Manager.plan(task, obs)          → [Subtask, Subtask, …]
       └─ loop until DONE / FAIL / max_subtasks:
            ├─ outcome = Worker.run(subtask)      → agent.run(subtask_prompt, reset=True)
            ├─ obs' = perceive_screen()
            └─ plan = Manager.replan(task, done, remaining, obs', outcome)   [PHP]
```

### Module responsibilities and boundaries

- **Manager** (`manager.py`): pure planning, no knowledge of tools or clicking.
  Two methods — `plan(task, observation) -> Plan` and
  `replan(task, completed, remaining, observation, last_outcome) -> Plan`. Each
  is one LLM call returning a structured subtask list, parsed defensively. Uses
  `settings.planning_model` if set, else `settings.llm_model`.
- **Worker** (`worker.py`): pure execution. `run(subtask, context) ->
  SubtaskOutcome`. Builds a focused single-subgoal prompt, calls
  `agent.run(prompt, reset=True)`, captures the `final_answer` text and an error
  flag. Reuses the entire existing tool stack — adds no new tools.
- **Orchestrator** (`orchestrator.py`): the only stateful loop. Owns
  termination (DONE / FAIL / `planning_max_subtasks`), calls Manager + Worker,
  threads observations between them. `run_task` delegates to it.

Nothing in `perception/`, `representation/`, `action/`, or `agent/tools.py`
changes.

### Why this shape

Manager and Worker each have one responsibility and a clean interface, testable
in isolation (mock the LLM for Manager; mock the agent for Worker). The
orchestrator holds the single loop. This matches Agent-Controller's existing
gated-layer convention (`memory/`, `recovery/`) and reuses the whole
agent/tools/memory/recovery stack as the Worker.

## Data models (`planning/models.py`)

Plain dataclasses in the style of `memory/models.py`. Nothing persists in
Phase 1, so no `to_dict`/`from_dict` is required.

```python
@dataclass
class Subtask:
    goal: str                          # "打开计算器" — what to accomplish
    context: str = ""                  # Manager's notes/hints for this subtask (C_{s_i})
    done: bool = False                 # set True once executed & accepted
    status: str = "pending"            # "pending" | "done" | "failed"

@dataclass
class Plan:
    subtasks: List[Subtask]
    def next_pending(self) -> Optional[Subtask]: ...   # first not-done subtask
    def remaining(self) -> List[Subtask]: ...          # all not-done
    def completed(self) -> List[Subtask]: ...          # all done

@dataclass
class SubtaskOutcome:
    subtask: Subtask
    result: str                        # Worker's final_answer text
    error: bool = False                # True if agent.run raised / signaled failure
    observation_changed: bool = False  # did the screen change during the subtask?
```

**Notes:**
- `Subtask.context` carries the Manager's per-subtask guidance (Agent-S's
  `C_{s_i}`), kept as free text the planner writes and the Worker reads.
- `SubtaskOutcome` is intentionally lean for Phase 1. The richer
  textual-reward summary Agent-S's Self-Evaluator produces is Phase 3 and is
  deliberately not built now. `observation_changed` reuses
  `perception.compare.images_differ` (already used by action verification) to
  give the Manager a real replanning signal without a separate evaluator LLM
  call.
- No new fields on `TrajectoryStep`/`Trajectory`; the existing recorder already
  captures every Worker action. Phase 1 adds no persistence.

## Control logic

### Manager prompting

`plan()` sends the LLM the user task + current screen markup + an instruction to
decompose into an ordered list of concrete subgoals, each with optional context.
The Manager asks for a **fenced JSON array**
(`[{"goal": "...", "context": "..."}]`) and parses with a tolerant extractor:
locate the first `[` through the last `]`, `json.loads`, and on any failure fall
back to one-subtask-per-line. The parser never raises (mirrors the OCR/UIA
defensive style).

`replan()` sends the task + completed subtask goals + remaining subtasks + new
markup + the last `SubtaskOutcome`, asking for a revised **remaining** list. It
never rewrites completed history. An empty returned list signals the Manager
judged the task complete (DONE) or, when accompanied by a failure note,
unrecoverable (FAIL).

### Orchestrator loop

```python
plan = manager.plan(task, perceive_screen())
guard = 0
failures = 0
while guard < settings.planning_max_subtasks:
    guard += 1
    sub = plan.next_pending()
    if sub is None:                         # nothing left → success
        return _final(plan, "all subtasks done")
    before = capture()
    outcome = worker.run(sub, sub.context)
    if outcome.error:
        sub.status = "failed"
        failures += 1
        if failures >= settings.planning_max_failures:
            return _final(plan, "max failures reached")
    else:
        sub.status = "done"
        sub.done = True
        failures = 0
    outcome.observation_changed = images_differ(before, capture())
    if settings.planning_replan:            # PHP on (default)
        plan = manager.replan(task, plan.completed(), plan.remaining(),
                              perceive_screen(), outcome)
    # else: keep original plan, advance to next pending
return _final(plan, "max subtasks reached")
```

`capture()` / `perceive_screen()` reuse the perception hub. `_final` assembles a
human-readable result string from the plan and a termination reason.

### Termination (all bounded)

1. **DONE** — `next_pending()` returns `None` (Manager emptied the remaining
   list, judging the task complete).
2. **FAIL** — `planning_max_failures` consecutive subtask failures.
3. **Cap** — `guard` reaches `planning_max_subtasks` (hard loop ceiling, like
   the `guard` loops elsewhere in the codebase).

### Worker prompt and context isolation

The Worker builds a focused single-subgoal prompt (subtask goal + context + a
short reminder of available tools) and calls `agent.run(prompt, reset=True)`.
`reset=True` clears the agent's message history so each subtask gets a fresh
context window — the isolation Agent-S's Worker depends on — while the
**process-global recorder and checkpoint stack persist** (they are module-level
singletons, not ContextVars, precisely because smolagents runs tools in a worker
thread). So every subtask's actions still accrue into the one task trajectory
and share stuck-detection.

### Cost

`plan()` is one LLM call; each subtask adds one `replan()` call under PHP, i.e.
N+1 planning calls for an N-subtask task on top of execution. Setting
`planning_replan=false` collapses to plan-once (no separate codepath). Manager
calls use `planning_model` when set, else `llm_model`.

## Integration with `run_task` (`memory/runner.py`)

One new branch; the rest of `run_task` is unchanged:

```python
def run_task(agent, task):
    mem_on, rec_on = settings.memory_enabled, settings.recovery_enabled
    plan_on = settings.planning_enabled
    if not mem_on and not rec_on and not plan_on:
        return agent.run(task)
    # ... existing recorder/stack setup (unchanged) ...
    try:
        if plan_on:
            result = Orchestrator(agent).run(task)   # new path
        else:
            result = agent.run(task)                 # today's path
    finally:
        # ... existing clear (unchanged) ...
    # ... existing persist-trajectory (unchanged) ...
    return result
```

The orchestrator runs inside the existing recorder + stack brackets, so memory
recording and recovery behave exactly as today: the whole task is one recorded
trajectory, recalled as one. No change to trajectory storage or recall.

## Configuration (`config.py`, `.env.example`)

A new gated block. Hierarchical planning defaults on; the flat loop remains
available as an escape hatch via `planning_enabled=False`:

```python
planning_enabled: bool = True           # on by default; False → flat loop escape hatch
planning_model: str = ""                # "" → use llm_model
planning_max_subtasks: int = 20         # hard loop ceiling
planning_max_failures: int = 3          # consecutive subtask failures → abort
planning_replan: bool = True            # PHP; false = plan-once
```

`.env.example` gains the matching commented variables.

## Error handling and degradation (best-effort, matches existing conventions)

- Manager LLM call fails or returns unparseable output → log a warning and fall
  back to a single subtask equal to the whole task (degrades to today's flat
  run). Never raises.
- Worker `agent.run` raises → caught, recorded as `SubtaskOutcome(error=True)`;
  the Manager replans around it; `planning_max_failures` bounds runaway.
- `perceive_screen()` / `images_differ` failure → treat observation as
  unchanged/empty; planning continues.
- Any unexpected orchestrator error → log and fall back to `agent.run(task)`, so
  a planning bug can never make a task un-runnable.

## Testing

No real screen or LLM needed; follows the `test_memory_*` / `test_recovery_*`
patterns (inject fakes, drive deterministically).

- `tests/test_planning_models.py` — `Plan.next_pending/remaining/completed`,
  status transitions.
- `tests/test_planning_manager.py` — fake LLM returning canned JSON → assert
  parsed `Subtask`s; malformed text → assert single-subtask fallback (no raise).
- `tests/test_planning_orchestrator.py` — inject a fake Manager (scripted plans)
  + fake Worker (scripted outcomes); assert the loop advances, replans, and
  terminates on DONE / cap / consecutive-failures. Zero model/screen deps.
- `tests/test_planning_runner.py` — `planning_enabled=False` → `run_task` calls
  `agent.run` once (today's path); `=True` → routes through the Orchestrator.
  Assert recorder/stack still bracket correctly.
- Manual: `PLANNING_ENABLED=true python -m agent_controller.cli "<task>"`
  exercises the real path.

## Documentation updates

- `README.md` — config table gains the `PLANNING_*` rows; roadmap marks
  hierarchical planning as in progress.
- `CLAUDE.md` — a new `planning/` layer bullet plus the gated-layer description
  (parallel to the `memory/` and `recovery/` entries).
- `.env.example` — the new commented variables.

## Out of scope (Phase 1)

- Mixture-of-Grounding router (Phase 2).
- Self-Evaluator / reflection / narrative+episodic memory summaries (Phase 3).
- Behavior Best-of-N (Phase 4, possibly dropped).
- Any new action tools or changes to perception/representation/action layers.
- Persisting plans or subtask outcomes to disk.
