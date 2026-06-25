# Experience Memory + Reflection (Phase 3) — Design Spec

**Status:** Approved for planning
**Date:** 2026-06-25
**Phase:** 3 of the Agent-S upgrade roadmap
**Reference:** Agent-S (https://github.com/simular-ai/Agent-S) — experience memory + reflection.

## Goal

Upgrade the existing action-memory layer (`memory/`) from a raw trajectory archive into a reusable **experience asset**: record both successes and failures, automatically reflect on each run to produce a concise lesson, and asynchronously extract generalized `ExperienceSkill` procedures that the agent can recall by current sub-goal or task similarity. The result should make the agent faster and more robust on repeated or analogous tasks, without changing the external tool surface more than necessary.

## Background: memory today

Current `memory/` records only **successful** trajectories:

- `TrajectoryRecorder` collects `TrajectoryStep`s during a run.
- `run_task` persists a non-empty trajectory only when the run returns successfully.
- `MemoryStore` keeps a bounded JSON file (`memory/trajectories.json`), keyed by task string.
- `RecallTool` queries via `recent` or `similarity` strategy and renders the raw step list.

This is v1 "remember what worked". Phase 3 adds:

1. **Failure memory** — failed runs are also worth recalling (what NOT to do).
2. **Automatic reflection** — after every run, ask an LLM to summarize why it succeeded/failed and what to watch out for.
3. **Experience skills** — generalize repeated successful paths into reusable step templates.
4. **Finer-grained recall** — match by sub-goal / tags, not only whole-task string similarity.

## Decisions (locked during brainstorming)

1. **Scope:** unified storage + phased features. We extend `Trajectory` and add `ExperienceSkill`, `ExperienceStore`, and reflection, all inside `memory/`.
2. **Record failures:** yes. `success: bool` added to `Trajectory`; failed runs are persisted with a reflection.
3. **Reflection is automatic and LLM-based:** a single post-run prompt produces `reflection` text and `tags`.
4. **Skill extraction is asynchronous/batched:** triggered when N successful trajectories share similar tags or task pattern, not after every run.
5. **Storage:** one `ExperienceStore` unifies trajectories + skills + anti-patterns, replacing direct `MemoryStore` usage for recall. `MemoryStore` remains the low-level persistence helper.
6. **Recall surface:** `RecallTool` stays; it now returns a richer block containing matched skills first, then trajectories, then anti-patterns.
7. **Gated and best-effort:** each new capability has its own enable flag; failures degrade silently.

## Architecture

### Package layout

```
src/agent_controller/memory/
├── models.py           # extended Trajectory + TrajectoryStep + new ExperienceSkill
├── store.py            # MemoryStore (existing, unchanged public surface)
├── experience.py       # ExperienceStore: unified trajectories/skills/anti-patterns + recall
├── reflection.py       # ReflectionEngine: post-run LLM reflection
├── skill_extractor.py  # ExperienceSkillExtractor: batch abstract skills from trajectories
├── similarity.py       # existing task similarity; extended with tag overlap
├── recall.py           # updated render_markup + strategy signatures
├── recorder.py         # unchanged
└── runner.py           # orchestrate reflection + persistence + extraction hooks
```

### Data model (`memory/models.py`)

```python
@dataclass
class Trajectory:
    task: str
    app: str = ""
    success: bool = True          # NEW
    reflection: str = ""          # NEW: LLM lesson
    tags: List[str] = field(default_factory=list)  # NEW: e.g. ["open-app", "calc"]
    steps: List[TrajectoryStep] = field(default_factory=list)
    created_at: str = ""

@dataclass
class ExperienceSkill:
    name: str
    when: str                     # natural-language applicability
    tags: List[str]               # match current sub-goal / task
    prerequisites: List[str]      # conditions that must hold
    steps: List[str]              # generalized procedure
    source_tasks: List[str]       # which tasks contributed
    success_count: int = 0
    failure_count: int = 0        # times this skill was attempted and failed
    created_at: str = ""
    updated_at: str = ""

@dataclass
class AntiPattern:
    # lightweight failure lesson extracted from failed trajectories
    symptom: str                  # what went wrong
    cause: str                    # why
    workaround: str               # how to avoid / recover
    tags: List[str]
    source_task: str
    created_at: str
```

### Unified experience store (`memory/experience.py`)

```python
class ExperienceStore:
    def __init__(self, memory_path: str, skills_path: str, anti_patterns_path: str):
        self._traj_store = MemoryStore(memory_path)
        self._skills_path = Path(skills_path)
        self._anti_path = Path(anti_patterns_path)

    def add_trajectory(self, traj: Trajectory) -> None: ...
    def load_trajectories(self) -> List[Trajectory]: ...

    def add_skill(self, skill: ExperienceSkill) -> None: ...
    def load_skills(self) -> List[ExperienceSkill]: ...

    def add_anti_pattern(self, ap: AntiPattern) -> None: ...
    def load_anti_patterns(self) -> List[AntiPattern]: ...

    def recall(self, task: str, context: str = "", limit_skills: int = 2,
               limit_trajs: int = 3, limit_anti: int = 1) -> ExperienceRecallResult: ...
```

### Reflection engine (`memory/reflection.py`)

After a run finishes (success or failure), `ReflectionEngine.reflect(task, steps, result_error)` calls a cheap text LLM (`LLM_MODEL` by default, overridable via `REFLECTION_MODEL`) with a short prompt:

```
Task: {task}
Steps: ...
Outcome: success / error: ...

Summarize in 1-2 sentences:
- What was the key to success, or the root cause of failure?
- What should be watched or avoided next time?
Return JSON: {"reflection": "...", "tags": ["..."]}
```

Best-effort: parse failures leave `reflection=""` and `tags=[]`.

### Skill extractor (`memory/skill_extractor.py`)

Runs periodically or on demand when the number of **untapped successful trajectories** reaches `experience_skill_extract_threshold` (default 3) for a tag cluster. It:

1. Clusters successful trajectories by tag overlap.
2. Sends the cluster to an LLM with a prompt asking for a generalized `ExperienceSkill`.
3. Deduplicates against existing skills by name/tag overlap.
4. Saves the new skill and marks trajectories as tapped.

Trigger points:
- At the end of `run_task` if `experience_auto_extract=true`.
- Via a new optional `extract_skills()` maintenance tool/CLI command (out of scope for first pass).

### Recall result and rendering

```python
@dataclass
class ExperienceRecallResult:
    skills: List[ExperienceSkill]
    trajectories: List[Trajectory]
    anti_patterns: List[AntiPattern]
```

`render_markup` produces a structured block:

```markdown
## 可复用经验
[skill name]
适用场景: [when]
前置条件: [...]
步骤:
1. ...
2. ...

## 历史任务
### [task] — [成功/失败]
[reflection]
1. click target=... -> changed

## 避坑提示
- [symptom]: [workaround]
```

### Tool / CLI surface

- `RecallTool` remains `recall(task)`. It now returns the richer markup from `ExperienceStore.recall()`.
- No new mandatory agent tools. The reflection and extraction happen automatically inside `run_task`.
- Optional CLI command `python -m agent_controller.cli extract-skills` to force skill extraction (future; not in first pass).

### Runner integration (`memory/runner.py`)

New flow inside `run_task`:

1. Run agent as today.
2. Build `Trajectory` from recorder.
3. If `reflection_enabled`:
   - Call `ReflectionEngine.reflect()` to populate `reflection` + `tags`.
4. Persist trajectory regardless of success/failure (if non-empty).
5. If `experience_auto_extract`:
   - Check if enough untapped successful trajectories exist; if so, run `ExperienceSkillExtractor.extract()`.

All steps are wrapped individually — a failure at any point never breaks the returned task result.

## Configuration & gating (`config.py`)

```python
# Existing memory_enabled remains the master switch.
reflection_enabled: bool = True                   # REFLECTION_ENABLED
reflection_model: Optional[str] = None            # REFLECTION_MODEL (fallback to LLM_MODEL)
experience_auto_extract: bool = True              # EXPERIENCE_AUTO_EXTRACT
experience_skill_extract_threshold: int = 3       # EXPERIENCE_SKILL_EXTRACT_THRESHOLD
experience_store_path: str = "memory/experience_skills.json"  # EXPERIENCE_STORE_PATH
anti_patterns_path: str = "memory/anti_patterns.json"         # ANTI_PATTERNS_PATH
```

## Error handling

- Reflection parse failure → `reflection=""`, `tags=[]`; trajectory still persists.
- Skill extraction failure → logged, no new skill, no mark-as-tapped.
- Store read failure → empty list (same best-effort contract as `MemoryStore`).
- Recall failure → "（暂无历史记忆）" (same as today).

## Testing

- `test_memory_models.py` — `Trajectory.to_dict/from_dict` roundtrip with new fields.
- `test_memory_experience.py` (new) — `ExperienceStore` recall ordering, skill/anti-pattern persistence, tag matching.
- `test_memory_reflection.py` (new) — `ReflectionEngine.reflect()` with stubbed LLM; parse-failure fallback.
- `test_memory_skill_extractor.py` (new) — extraction threshold, dedup, marking tapped.
- `test_memory_runner.py` — extend to assert failed trajectories persist and reflection is called when enabled.
- `test_agent_tools.py` — `RecallTool` still works, now returns skills block when present.

All tests must be runnable without real LLM calls (inject stubbed `_complete`).

## Out of scope (Phase 4 / future)

- Online skill learning (updating skill success/failure counts during runs).
- Sub-goal-aware planning integration (Manager using recalled skills to build plans).
- Skill versioning / deprecation.
- Cross-session skill sharing or remote store.

## Reused existing code

- `Trajectory`/`TrajectoryStep` models.
- `MemoryStore` JSON persistence pattern.
- `task_similarity` for task-level matching.
- `run_task` session boundary.
- `RecallTool` agent tool.
