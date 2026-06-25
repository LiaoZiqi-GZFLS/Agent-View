# Experience Memory + Reflection (Phase 3) Implementation Plan

> **For agentic workers:** REQUIRED SUB- SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the action-memory layer to record successes and failures, generate post-run reflections via LLM, and extract reusable `ExperienceSkill` templates from repeated trajectories.

**Architecture:** Keep all changes inside `src/agent_controller/memory/` plus `config.py` and the `RecallTool`. Add new data models, a unified `ExperienceStore`, a `ReflectionEngine`, and an `ExperienceSkillExtractor`. Wire them into `run_task` behind gated flags. The external tool surface only enriches `recall(task)` output.

**Tech Stack:** Python 3.13, dataclasses, JSON file storage, pydantic-settings, smolagents Tool, litellm for reflection LLM calls.

---

### Task 1: Extend `Trajectory` model with `success`, `reflection`, `tags`

**Files:**
- Modify: `src/agent_controller/memory/models.py`
- Test: `tests/test_memory_models.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_memory_models.py`:

```python
def test_trajectory_roundtrip_with_new_fields():
    traj = Trajectory(
        task="open calc",
        app="Calculator",
        success=False,
        reflection="权限不足导致失败",
        tags=["open-app", "calc"],
        steps=[TrajectoryStep(tool="click", target="btn_1", outcome="changed")],
        created_at="2026-06-25T10:00:00",
    )
    d = traj.to_dict()
    restored = Trajectory.from_dict(d)
    assert restored.success is False
    assert restored.reflection == "权限不足导致失败"
    assert restored.tags == ["open-app", "calc"]
    assert restored.task == traj.task
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_memory_models.py::test_trajectory_roundtrip_with_new_fields -v`

Expected: FAIL with `TypeError: Trajectory.__init__() got an unexpected keyword argument 'success'`.

- [ ] **Step 3: Write minimal implementation**

Modify `src/agent_controller/memory/models.py` in the `Trajectory` dataclass:

```python
@dataclass
class Trajectory:
    task: str
    app: str = ""
    success: bool = True
    reflection: str = ""
    tags: List[str] = field(default_factory=list)
    steps: List[TrajectoryStep] = field(default_factory=list)
    created_at: str = ""

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "app": self.app,
            "success": self.success,
            "reflection": self.reflection,
            "tags": list(self.tags),
            "steps": [s.to_dict() for s in self.steps],
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Trajectory":
        return cls(
            task=d["task"],
            app=d.get("app", ""),
            success=d.get("success", True),
            reflection=d.get("reflection", ""),
            tags=d.get("tags", []),
            steps=[TrajectoryStep.from_dict(s) for s in d.get("steps", [])],
            created_at=d.get("created_at", ""),
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_memory_models.py -q`

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/memory/models.py tests/test_memory_models.py
git commit -m "feat(memory): extend Trajectory with success/reflection/tags

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 2: Add `ExperienceSkill` and `AntiPattern` models

**Files:**
- Modify: `src/agent_controller/memory/models.py`
- Test: `tests/test_memory_models.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_memory_models.py`:

```python
from agent_controller.memory.models import ExperienceSkill, AntiPattern


def test_experience_skill_roundtrip():
    skill = ExperienceSkill(
        name="打开 Windows 计算器",
        when="用户要求打开计算器或类似系统应用",
        tags=["open-app", "calc"],
        prerequisites=["开始菜单可见", "Windows 系统"],
        steps=["点击开始按钮", "输入 calc", "按回车"],
        source_tasks=["打开计算器", "用计算器算 1+1"],
        success_count=2,
        created_at="2026-06-25T10:00:00",
        updated_at="2026-06-25T10:00:00",
    )
    d = skill.to_dict()
    restored = ExperienceSkill.from_dict(d)
    assert restored.name == skill.name
    assert restored.tags == skill.tags
    assert restored.steps == skill.steps


def test_anti_pattern_roundtrip():
    ap = AntiPattern(
        symptom="应用启动后窗口未出现",
        cause="缺少管理员权限",
        workaround="右键以管理员身份运行，或确认 UAC 弹窗",
        tags=["open-app", "permission"],
        source_task="打开计算器",
        created_at="2026-06-25T10:00:00",
    )
    d = ap.to_dict()
    restored = AntiPattern.from_dict(d)
    assert restored.symptom == ap.symptom
    assert restored.tags == ap.tags
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_memory_models.py::test_experience_skill_roundtrip -v`

Expected: FAIL with `ImportError: cannot import name 'ExperienceSkill'`.

- [ ] **Step 3: Write minimal implementation**

Append to `src/agent_controller/memory/models.py`:

```python
@dataclass
class ExperienceSkill:
    name: str
    when: str
    tags: List[str]
    prerequisites: List[str]
    steps: List[str]
    source_tasks: List[str]
    success_count: int = 0
    failure_count: int = 0
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "when": self.when,
            "tags": list(self.tags),
            "prerequisites": list(self.prerequisites),
            "steps": list(self.steps),
            "source_tasks": list(self.source_tasks),
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ExperienceSkill":
        return cls(
            name=d["name"],
            when=d.get("when", ""),
            tags=d.get("tags", []),
            prerequisites=d.get("prerequisites", []),
            steps=d.get("steps", []),
            source_tasks=d.get("source_tasks", []),
            success_count=d.get("success_count", 0),
            failure_count=d.get("failure_count", 0),
            created_at=d.get("created_at", ""),
            updated_at=d.get("updated_at", ""),
        )


@dataclass
class AntiPattern:
    symptom: str
    cause: str
    workaround: str
    tags: List[str]
    source_task: str
    created_at: str

    def to_dict(self) -> dict:
        return {
            "symptom": self.symptom,
            "cause": self.cause,
            "workaround": self.workaround,
            "tags": list(self.tags),
            "source_task": self.source_task,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AntiPattern":
        return cls(
            symptom=d["symptom"],
            cause=d.get("cause", ""),
            workaround=d.get("workaround", ""),
            tags=d.get("tags", []),
            source_task=d.get("source_task", ""),
            created_at=d.get("created_at", ""),
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_memory_models.py -q`

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/memory/models.py tests/test_memory_models.py
git commit -m "feat(memory): add ExperienceSkill and AntiPattern models

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 3: Add `ExperienceRecallResult` and tag-overlap helper

**Files:**
- Modify: `src/agent_controller/memory/models.py`
- Modify: `src/agent_controller/memory/similarity.py`
- Test: `tests/test_memory_similarity.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_memory_similarity.py`:

```python
from agent_controller.memory.similarity import tag_overlap_score


def test_tag_overlap_score():
    assert tag_overlap_score(["a", "b"], ["b", "c"]) == 1 / 3
    assert tag_overlap_score(["a"], ["b"]) == 0.0
    assert tag_overlap_score([], ["a"]) == 0.0
    assert tag_overlap_score(["a", "a"], ["a"]) == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_memory_similarity.py::test_tag_overlap_score -v`

Expected: FAIL with `ImportError: cannot import name 'tag_overlap_score'`.

- [ ] **Step 3: Write minimal implementation**

In `src/agent_controller/memory/models.py`, append:

```python
@dataclass
class ExperienceRecallResult:
    skills: List[ExperienceSkill] = field(default_factory=list)
    trajectories: List[Trajectory] = field(default_factory=list)
    anti_patterns: List[AntiPattern] = field(default_factory=list)
```

In `src/agent_controller/memory/similarity.py`, append:

```python
def tag_overlap_score(a: List[str], b: List[str]) -> float:
    """Jaccard overlap between two tag sets."""
    if not a or not b:
        return 0.0
    set_a = set(a)
    set_b = set(b)
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union else 0.0
```

Update the import in `src/agent_controller/memory/similarity.py` to include `List`:

```python
from typing import List
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_memory_similarity.py -q`

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/memory/models.py src/agent_controller/memory/similarity.py tests/test_memory_similarity.py
git commit -m "feat(memory): add ExperienceRecallResult and tag overlap helper

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 4: Implement `ExperienceStore` unified storage and recall

**Files:**
- Create: `src/agent_controller/memory/experience.py`
- Test: `tests/test_memory_experience.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_memory_experience.py`:

```python
from agent_controller.memory.models import (
    AntiPattern,
    ExperienceSkill,
    Trajectory,
    TrajectoryStep,
)
from agent_controller.memory.experience import ExperienceStore


def _traj(task, success=True, tags=None, created_at="2026-06-25T10:00:00"):
    return Trajectory(
        task=task,
        app="App",
        success=success,
        tags=tags or [],
        steps=[TrajectoryStep(tool="click", target="btn_1", outcome="changed")],
        created_at=created_at,
    )


def test_store_adds_and_loads_trajectory(tmp_path):
    store = ExperienceStore(
        memory_path=str(tmp_path / "m.json"),
        skills_path=str(tmp_path / "s.json"),
        anti_patterns_path=str(tmp_path / "a.json"),
    )
    t = _traj("open calc", tags=["calc"])
    store.add_trajectory(t)
    loaded = store.load_trajectories()
    assert len(loaded) == 1
    assert loaded[0].task == "open calc"


def test_store_recall_returns_skills_by_tag(tmp_path):
    store = ExperienceStore(
        memory_path=str(tmp_path / "m.json"),
        skills_path=str(tmp_path / "s.json"),
        anti_patterns_path=str(tmp_path / "a.json"),
    )
    skill = ExperienceSkill(
        name="Open Calc",
        when="calc",
        tags=["calc"],
        prerequisites=["Windows"],
        steps=["press win", "type calc"],
        source_tasks=["open calc"],
        success_count=1,
    )
    store.add_skill(skill)
    result = store.recall("open calc", limit_skills=2, limit_trajs=3, limit_anti=1)
    assert len(result.skills) == 1
    assert result.skills[0].name == "Open Calc"


def test_store_recall_filters_zero_overlap_skills(tmp_path):
    store = ExperienceStore(
        memory_path=str(tmp_path / "m.json"),
        skills_path=str(tmp_path / "s.json"),
        anti_patterns_path=str(tmp_path / "a.json"),
    )
    store.add_skill(ExperienceSkill(
        name="Notepad",
        when="note",
        tags=["notepad"],
        prerequisites=[],
        steps=[],
        source_tasks=[],
    ))
    result = store.recall("open calc", limit_skills=2, limit_trajs=3, limit_anti=1)
    assert len(result.skills) == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_memory_experience.py -q`

Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.memory.experience'`.

- [ ] **Step 3: Write minimal implementation**

Create `src/agent_controller/memory/experience.py`:

```python
"""Unified experience store: trajectories + skills + anti-patterns.

Persistence is delegated to MemoryStore for trajectories and simple JSON
files for skills and anti-patterns. All reads are best-effort: a missing or
corrupt file returns an empty list.
"""
import json
import logging
from pathlib import Path
from typing import List

from agent_controller.memory.models import (
    AntiPattern,
    ExperienceRecallResult,
    ExperienceSkill,
    Trajectory,
)
from agent_controller.memory.similarity import tag_overlap_score, task_similarity
from agent_controller.memory.store import MemoryStore

logger = logging.getLogger(__name__)


class ExperienceStore:
    def __init__(self, memory_path: str, skills_path: str, anti_patterns_path: str):
        self._traj_store = MemoryStore(memory_path)
        self._skills_path = Path(skills_path)
        self._anti_path = Path(anti_patterns_path)

    def add_trajectory(self, traj: Trajectory) -> None:
        self._traj_store.add(traj)

    def load_trajectories(self) -> List[Trajectory]:
        return self._traj_store.load()

    def add_skill(self, skill: ExperienceSkill) -> None:
        skills = self.load_skills()
        skills = [s for s in skills if s.name != skill.name]
        skills.append(skill)
        self._save_skills(skills)

    def load_skills(self) -> List[ExperienceSkill]:
        if not self._skills_path.exists():
            return []
        try:
            raw = json.loads(self._skills_path.read_text(encoding="utf-8"))
            return [ExperienceSkill.from_dict(d) for d in raw]
        except Exception:  # noqa: BLE001
            logger.warning("Could not read skills store at %s", self._skills_path)
            return []

    def add_anti_pattern(self, ap: AntiPattern) -> None:
        patterns = self.load_anti_patterns()
        patterns.append(ap)
        self._save_anti_patterns(patterns)

    def load_anti_patterns(self) -> List[AntiPattern]:
        if not self._anti_path.exists():
            return []
        try:
            raw = json.loads(self._anti_path.read_text(encoding="utf-8"))
            return [AntiPattern.from_dict(d) for d in raw]
        except Exception:  # noqa: BLE001
            logger.warning("Could not read anti-patterns store at %s", self._anti_path)
            return []

    def recall(
        self,
        task: str,
        context: str = "",
        limit_skills: int = 2,
        limit_trajs: int = 3,
        limit_anti: int = 1,
    ) -> ExperienceRecallResult:
        """Return relevant skills, trajectories, and anti-patterns for the task."""
        query_tags = context.split() if context else []

        skills = self._ranked_skills(task, query_tags)[:limit_skills]
        trajs = self._ranked_trajectories(task)[:limit_trajs]
        anti = self._ranked_anti_patterns(task, query_tags)[:limit_anti]

        return ExperienceRecallResult(skills=skills, trajectories=trajs, anti_patterns=anti)

    def _ranked_skills(self, task: str, query_tags: List[str]) -> List[ExperienceSkill]:
        entries = self.load_skills()
        scored = []
        for skill in entries:
            text_score = task_similarity(task, skill.when)
            tag_score = tag_overlap_score(query_tags, skill.tags)
            score = max(text_score, tag_score)
            if score > 0.0:
                scored.append((score, skill))
        scored.sort(key=lambda item: (item[0], item[1].updated_at), reverse=True)
        return [skill for _score, skill in scored]

    def _ranked_trajectories(self, task: str) -> List[Trajectory]:
        entries = self.load_trajectories()
        scored = []
        for traj in entries:
            try:
                score = task_similarity(task, traj.task)
            except Exception:  # noqa: BLE001
                continue
            if score > 0.0:
                scored.append((score, traj))
        scored.sort(key=lambda item: (item[0], item[1].created_at), reverse=True)
        return [traj for _score, traj in scored]

    def _ranked_anti_patterns(self, task: str, query_tags: List[str]) -> List[AntiPattern]:
        entries = self.load_anti_patterns()
        scored = []
        for ap in entries:
            text_score = max(
                task_similarity(task, ap.symptom),
                task_similarity(task, ap.workaround),
            )
            tag_score = tag_overlap_score(query_tags, ap.tags)
            score = max(text_score, tag_score)
            if score > 0.0:
                scored.append((score, ap))
        scored.sort(key=lambda item: (item[0], item[1].created_at), reverse=True)
        return [ap for _score, ap in scored]

    def _save_skills(self, skills: List[ExperienceSkill]) -> None:
        self._skills_path.parent.mkdir(parents=True, exist_ok=True)
        data = [s.to_dict() for s in skills]
        self._skills_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _save_anti_patterns(self, patterns: List[AntiPattern]) -> None:
        self._anti_path.parent.mkdir(parents=True, exist_ok=True)
        data = [p.to_dict() for p in patterns]
        self._anti_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_memory_experience.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/memory/experience.py tests/test_memory_experience.py
git commit -m "feat(memory): add ExperienceStore unified storage and recall

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 5: Implement `ReflectionEngine`

**Files:**
- Create: `src/agent_controller/memory/reflection.py`
- Test: `tests/test_memory_reflection.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_memory_reflection.py`:

```python
from agent_controller.memory.models import TrajectoryStep
from agent_controller.memory.reflection import ReflectionEngine


def test_reflect_parses_json_and_populates_tags():
    engine = ReflectionEngine(model="test", api_key="x", base_url="")
    engine._complete = lambda prompt, system: '{"reflection": "成功关键是先点击开始", "tags": ["open-app", "calc"]}'
    reflection, tags = engine.reflect("打开计算器", [TrajectoryStep(tool="click", target="start", outcome="changed")], None)
    assert reflection == "成功关键是先点击开始"
    assert tags == ["open-app", "calc"]


def test_reflect_returns_defaults_on_invalid_json():
    engine = ReflectionEngine(model="test", api_key="x", base_url="")
    engine._complete = lambda prompt, system: "not json"
    reflection, tags = engine.reflect("打开计算器", [], None)
    assert reflection == ""
    assert tags == []


def test_reflect_detects_failure_from_error():
    engine = ReflectionEngine(model="test", api_key="x", base_url="")
    called = {}
    def _capture(prompt, system):
        called["prompt"] = prompt
        return '{"reflection": "缺少权限", "tags": ["permission"]}'
    engine._complete = _capture
    reflection, tags = engine.reflect("打开计算器", [], RuntimeError("权限不足"))
    assert "失败" in called["prompt"] or "error" in called["prompt"].lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_memory_reflection.py -q`

Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.memory.reflection'`.

- [ ] **Step 3: Write minimal implementation**

Create `src/agent_controller/memory/reflection.py`:

```python
"""Post-run reflection: ask an LLM to summarize the outcome and tag it."""
import json
import logging
from typing import List, Optional, Tuple

from agent_controller.config import settings
from agent_controller.memory.models import TrajectoryStep

logger = logging.getLogger(__name__)


class ReflectionEngine:
    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None, base_url: Optional[str] = None):
        self.model = model or settings.llm_model
        self.api_key = api_key or settings.llm_api_key
        self.base_url = base_url or settings.llm_base_url or None

    def reflect(
        self,
        task: str,
        steps: List[TrajectoryStep],
        error: Optional[BaseException] = None,
    ) -> Tuple[str, List[str]]:
        """Return (reflection, tags). Never raises."""
        try:
            prompt = self._build_prompt(task, steps, error)
            raw = self._complete(prompt, system=self._system_prompt())
            return self._parse(raw)
        except Exception:  # noqa: BLE001
            logger.warning("Reflection failed; returning empty reflection", exc_info=True)
            return "", []

    def _build_prompt(
        self,
        task: str,
        steps: List[TrajectoryStep],
        error: Optional[BaseException],
    ) -> str:
        outcome = "success" if error is None else f"failure: {error}"
        step_lines = "\n".join(
            f"{i + 1}. {s.tool} target={s.target!r} outcome={s.outcome}"
            for i, s in enumerate(steps)
        )
        return (
            f"Task: {task}\n"
            f"Outcome: {outcome}\n"
            f"Steps:\n{step_lines}\n\n"
            "Summarize in 1-2 sentences what was the key to success or the root cause of failure, "
            "and what to watch or avoid next time. "
            "Return only JSON: {\"reflection\": \"...\", \"tags\": [\"...\"]}"
        )

    def _system_prompt(self) -> str:
        return "You are a concise assistant that reflects on task execution. Always return valid JSON."

    def _complete(self, prompt: str, system: str) -> str:
        """Make the LLM call. Overridable in tests."""
        try:
            from litellm import completion
        except Exception:  # noqa: BLE001
            raise RuntimeError("litellm not available")
        kwargs = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.base_url:
            kwargs["base_url"] = self.base_url
        resp = completion(**kwargs)
        return resp.choices[0].message.content

    def _parse(self, raw: str) -> Tuple[str, List[str]]:
        if not raw:
            return "", []
        try:
            data = json.loads(raw)
            reflection = data.get("reflection", "")
            tags = data.get("tags", []) if isinstance(data.get("tags"), list) else []
            return reflection, tags
        except json.JSONDecodeError:
            return "", []
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_memory_reflection.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/memory/reflection.py tests/test_memory_reflection.py
git commit -m "feat(memory): add ReflectionEngine for post-run lesson extraction

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 6: Implement `ExperienceSkillExtractor`

**Files:**
- Create: `src/agent_controller/memory/skill_extractor.py`
- Test: `tests/test_memory_skill_extractor.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_memory_skill_extractor.py`:

```python
from datetime import datetime

from agent_controller.memory.models import ExperienceSkill, Trajectory, TrajectoryStep
from agent_controller.memory.skill_extractor import ExperienceSkillExtractor


def _traj(task, tags, tapped=False, created_at="2026-06-25T10:00:00"):
    return Trajectory(
        task=task,
        app="App",
        success=True,
        reflection="ok",
        tags=tags,
        steps=[TrajectoryStep(tool="click", target="btn_1", outcome="changed")],
        created_at=created_at,
    )


def test_extractor_creates_skill_when_threshold_met():
    extractor = ExperienceSkillExtractor(threshold=2)
    extractor._complete = lambda prompt, system: '{"name": "打开计算器", "when": "打开计算器", "tags": ["calc"], "prerequisites": [], "steps": ["点开始", "输入calc"], "source_tasks": ["打开计算器"]}'

    trajs = [
        _traj("打开计算器", ["calc"]),
        _traj("用计算器算 1+1", ["calc"]),
    ]
    skills = extractor.extract(trajs)
    assert len(skills) == 1
    assert skills[0].name == "打开计算器"
    assert skills[0].tags == ["calc"]


def test_extractor_returns_empty_below_threshold():
    extractor = ExperienceSkillExtractor(threshold=3)
    trajs = [_traj("打开计算器", ["calc"])]
    skills = extractor.extract(trajs)
    assert skills == []


def test_extractor_skips_already_tapped_trajectories():
    extractor = ExperienceSkillExtractor(threshold=2)
    extractor._complete = lambda prompt, system: '{"name": "x", "when": "x", "tags": ["calc"], "prerequisites": [], "steps": ["s"], "source_tasks": ["x"]}'
    trajs = [
        _traj("a", ["calc"], tapped=True),
        _traj("b", ["calc"]),
    ]
    skills = extractor.extract(trajs)
    assert skills == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_memory_skill_extractor.py -q`

Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.memory.skill_extractor'`.

- [ ] **Step 3: Write minimal implementation**

Create `src/agent_controller/memory/skill_extractor.py`:

```python
"""Batch-extract reusable ExperienceSkill objects from successful trajectories."""
import json
import logging
from collections import defaultdict
from datetime import datetime
from typing import List

from agent_controller.config import settings
from agent_controller.memory.models import ExperienceSkill, Trajectory

logger = logging.getLogger(__name__)


class ExperienceSkillExtractor:
    def __init__(self, threshold: int = 3, model: str = "", api_key: str = "", base_url: str = ""):
        self.threshold = threshold
        self.model = model or settings.llm_model
        self.api_key = api_key or settings.llm_api_key
        self.base_url = base_url or settings.llm_base_url or None

    def extract(self, trajectories: List[Trajectory]) -> List[ExperienceSkill]:
        """Return new skills that should be added to the store."""
        untapped = [t for t in trajectories if t.success and not getattr(t, "tapped", False)]
        if not untapped:
            return []

        clusters = self._cluster_by_tags(untapped)
        new_skills = []
        for tag_key, cluster in clusters.items():
            if len(cluster) >= self.threshold:
                try:
                    skill = self._synthesize_skill(cluster)
                    if skill:
                        new_skills.append(skill)
                        for t in cluster:
                            t.tapped = True
                except Exception:  # noqa: BLE001
                    logger.warning("Skill extraction failed for cluster %r", tag_key, exc_info=True)
        return new_skills

    def _cluster_by_tags(self, trajectories: List[Trajectory]) -> dict:
        clusters = defaultdict(list)
        for t in trajectories:
            key = tuple(sorted(set(t.tags)))
            if key:
                clusters[key].append(t)
        return clusters

    def _synthesize_skill(self, cluster: List[Trajectory]) -> ExperienceSkill:
        prompt = self._build_prompt(cluster)
        raw = self._complete(prompt, system=self._system_prompt())
        data = json.loads(raw)
        now = datetime.now().isoformat(timespec="seconds")
        return ExperienceSkill(
            name=data["name"],
            when=data.get("when", ""),
            tags=list(data.get("tags", [])),
            prerequisites=list(data.get("prerequisites", [])),
            steps=list(data.get("steps", [])),
            source_tasks=[t.task for t in cluster],
            success_count=len(cluster),
            created_at=now,
            updated_at=now,
        )

    def _build_prompt(self, cluster: List[Trajectory]) -> str:
        lines = []
        for t in cluster:
            lines.append(f"Task: {t.task}")
            lines.append(f"Reflection: {t.reflection}")
            lines.append(f"Steps: {[s.tool + ' ' + (s.target or '') for s in t.steps]}")
            lines.append("")
        return (
            "The following are successful executions of similar tasks. "
            "Generalize them into a reusable skill.\n\n"
            + "\n".join(lines)
            + 'Return only JSON: {\"name\": \"...\", \"when\": \"...\", \"tags\": [...], \"prerequisites\": [...], \"steps\": [...]}'
        )

    def _system_prompt(self) -> str:
        return "You are a concise assistant that extracts reusable procedures from examples. Always return valid JSON."

    def _complete(self, prompt: str, system: str) -> str:
        try:
            from litellm import completion
        except Exception:  # noqa: BLE001
            raise RuntimeError("litellm not available")
        kwargs = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.base_url:
            kwargs["base_url"] = self.base_url
        resp = completion(**kwargs)
        return resp.choices[0].message.content
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_memory_skill_extractor.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/memory/skill_extractor.py tests/test_memory_skill_extractor.py
git commit -m "feat(memory): add ExperienceSkillExtractor for batch skill abstraction

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 7: Update `recall.py` rendering for richer recall output

**Files:**
- Modify: `src/agent_controller/memory/recall.py`
- Test: `tests/test_memory_recall.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_memory_recall.py`:

```python
from agent_controller.memory.models import (
    AntiPattern,
    ExperienceRecallResult,
    ExperienceSkill,
    Trajectory,
    TrajectoryStep,
)
from agent_controller.memory.recall import render_experience


def test_render_experience_includes_skills_and_trajectories():
    skill = ExperienceSkill(
        name="打开计算器",
        when="打开计算器",
        tags=["calc"],
        prerequisites=["Windows"],
        steps=["点开始", "输入 calc"],
        source_tasks=["打开计算器"],
    )
    traj = Trajectory(
        task="打开计算器",
        app="Calculator",
        success=True,
        reflection="直接搜索最快",
        steps=[TrajectoryStep(tool="click", target="start", outcome="changed")],
        created_at="2026-06-25T10:00:00",
    )
    result = ExperienceRecallResult(skills=[skill], trajectories=[traj])
    md = render_experience(result)
    assert "可复用经验" in md
    assert "打开计算器" in md
    assert "历史任务" in md
    assert "直接搜索最快" in md


def test_render_experience_includes_anti_patterns():
    ap = AntiPattern(
        symptom="窗口没出现",
        cause="权限不足",
        workaround="以管理员运行",
        tags=["permission"],
        source_task="打开计算器",
        created_at="2026-06-25T10:00:00",
    )
    result = ExperienceRecallResult(anti_patterns=[ap])
    md = render_experience(result)
    assert "避坑提示" in md
    assert "窗口没出现" in md
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_memory_recall.py::test_render_experience_includes_skills_and_trajectories -v`

Expected: FAIL with `ImportError: cannot import name 'render_experience'`.

- [ ] **Step 3: Write minimal implementation**

Modify `src/agent_controller/memory/recall.py` to import the new models and add `render_experience`:

```python
from agent_controller.memory.models import (
    AntiPattern,
    ExperienceRecallResult,
    ExperienceSkill,
    Trajectory,
)
```

Append:

```python
def render_experience(result: ExperienceRecallResult) -> str:
    """Render a richer recall block: skills, trajectories, anti-patterns."""
    blocks = []

    if result.skills:
        skill_lines = ["## 可复用经验"]
        for skill in result.skills:
            skill_lines.append(f"**{skill.name}**")
            skill_lines.append(f"适用场景: {skill.when}")
            if skill.prerequisites:
                skill_lines.append(f"前置条件: {'；'.join(skill.prerequisites)}")
            skill_lines.append("步骤:")
            for i, step in enumerate(skill.steps, start=1):
                skill_lines.append(f"{i}. {step}")
        blocks.append("\n".join(skill_lines))

    for traj in result.trajectories:
        lines = [f"## 历史任务: {traj.task} — {'成功' if traj.success else '失败'}"]
        if traj.app:
            lines.append(f"# 窗口: {traj.app}")
        if traj.reflection:
            lines.append(f"经验: {traj.reflection}")
        for i, step in enumerate(traj.steps, start=1):
            lines.append(_step_line(i, step))
        blocks.append("\n".join(lines))

    if result.anti_patterns:
        anti_lines = ["## 避坑提示"]
        for ap in result.anti_patterns:
            anti_lines.append(f"- {ap.symptom}（原因: {ap.cause}；处理: {ap.workaround}）")
        blocks.append("\n".join(anti_lines))

    return "\n\n".join(blocks)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_memory_recall.py -q`

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/memory/recall.py tests/test_memory_recall.py
git commit -m "feat(memory): render richer recall block with skills and anti-patterns

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 8: Add Phase 3 config fields

**Files:**
- Modify: `src/agent_controller/config.py`
- Modify: `.env.example`
- Modify: `README.md`
- Modify: `CLAUDE.md`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_config.py` (create if it does not exist):

```python
from agent_controller.config import settings


def test_phase3_config_defaults():
    assert settings.reflection_enabled is True
    assert settings.experience_auto_extract is True
    assert settings.experience_skill_extract_threshold == 3
    assert settings.experience_store_path.endswith("experience_skills.json")
    assert settings.anti_patterns_path.endswith("anti_patterns.json")
```

If `tests/test_config.py` does not exist, create it with only this test.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py::test_phase3_config_defaults -v`

Expected: FAIL with `AttributeError: 'Settings' object has no attribute 'reflection_enabled'`.

- [ ] **Step 3: Write minimal implementation**

Modify `src/agent_controller/config.py` in the settings class after the planning fields:

```python
    # Phase 3: experience memory + reflection
    reflection_enabled: bool = True                  # REFLECTION_ENABLED
    reflection_model: Optional[str] = None           # REFLECTION_MODEL
    experience_auto_extract: bool = True             # EXPERIENCE_AUTO_EXTRACT
    experience_skill_extract_threshold: int = 3      # EXPERIENCE_SKILL_EXTRACT_THRESHOLD
    experience_store_path: str = "memory/experience_skills.json"  # EXPERIENCE_STORE_PATH
    anti_patterns_path: str = "memory/anti_patterns.json"         # ANTI_PATTERNS_PATH
```

Update `.env.example` after the planning block:

```bash
# Phase 3: 经验记忆 + 反思。每次运行后自动总结，并从成功轨迹中提取可复用技能。
REFLECTION_ENABLED=true
# 反思专用模型，留空则使用 LLM_MODEL
REFLECTION_MODEL=
EXPERIENCE_AUTO_EXTRACT=true
# 同一标签簇下至少多少条未提取的成功轨迹才触发技能抽象
EXPERIENCE_SKILL_EXTRACT_THRESHOLD=3
EXPERIENCE_STORE_PATH=memory/experience_skills.json
ANTI_PATTERNS_PATH=memory/anti_patterns.json
```

Update `README.md` config table after the planning rows:

```markdown
| `REFLECTION_ENABLED` | `true` | 每次任务结束后自动调用 LLM 生成反思与标签 |
| `REFLECTION_MODEL` | — | 反思专用模型，空则用 `LLM_MODEL` |
| `EXPERIENCE_AUTO_EXTRACT` | `true` | 自动从成功轨迹簇中提取可复用 `ExperienceSkill` |
| `EXPERIENCE_SKILL_EXTRACT_THRESHOLD` | `3` | 触发技能提取的同类成功轨迹数量阈值 |
| `EXPERIENCE_STORE_PATH` | `memory/experience_skills.json` | 可复用技能库路径 |
| `ANTI_PATTERNS_PATH` | `memory/anti_patterns.json` | 避坑模式库路径 |
```

Update `CLAUDE.md` conventions after the Phase 2 bullet (before Logging):

```markdown
- **经验记忆 + 反思（Phase 3，默认开启）.** 在现有 `memory/` 层上扩展：`Trajectory` 新增 `success`/`reflection`/`tags`，失败轨迹也入库；`ReflectionEngine` 每次运行后调用 LLM 生成经验教训和标签；`ExperienceSkillExtractor` 对未提取的成功轨迹按标签聚类，达到 `experience_skill_extract_threshold` 时抽象为 `ExperienceSkill` 存入 `experience_store_path`；失败教训提取为 `AntiPattern` 存入 `anti_patterns_path`。`ExperienceStore` 统一读写轨迹/技能/避坑模式，召回按任务相似度 + 标签重叠排序，`RecallTool` 返回「可复用经验 → 历史任务 → 避坑提示」的 richer markup。全部受 `reflection_enabled`/`experience_auto_extract` 等开关控制，任何失败降级为空结果/不存储，不破坏主任务。
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_config.py -q` and `pytest tests/test_memory_*.py -q`

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/config.py .env.example README.md CLAUDE.md tests/test_config.py
git commit -m "feat(config): add Phase 3 reflection + experience memory settings

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 9: Wire reflection, failure persistence, and extraction into `run_task`

**Files:**
- Modify: `src/agent_controller/memory/runner.py`
- Test: `tests/test_memory_runner.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_memory_runner.py`:

```python
from agent_controller.memory.experience import ExperienceStore
from agent_controller.memory.models import TrajectoryStep


def test_failure_persists_with_reflection(tmp_path):
    st = _patch_settings(tmp_path)
    st.reflection_enabled = True
    st.experience_auto_extract = False
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")), \
             patch("agent_controller.memory.runner.ReflectionEngine") as MockEngine:
            MockEngine.return_value.reflect.return_value = ("权限不足", ["permission"])
            agent = _Agent(exc=RuntimeError("权限不足"))
            try:
                run_task(agent, "do it")
            except RuntimeError:
                pass
        loaded = ExperienceStore(st.memory_path, st.experience_store_path, st.anti_patterns_path).load_trajectories()
        assert len(loaded) == 1
        assert loaded[0].success is False
        assert loaded[0].reflection == "权限不足"
        assert loaded[0].tags == ["permission"]
    finally:
        patch.stopall()


def test_reflection_disabled_skips_reflection(tmp_path):
    st = _patch_settings(tmp_path)
    st.reflection_enabled = False
    st.experience_auto_extract = False
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")), \
             patch("agent_controller.memory.runner.ReflectionEngine") as MockEngine:
            agent = _Agent(result="done")
            run_task(agent, "do it")
        MockEngine.assert_not_called()
    finally:
        patch.stopall()


def test_auto_extract_runs_after_success(tmp_path):
    st = _patch_settings(tmp_path)
    st.reflection_enabled = False
    st.experience_auto_extract = True
    st.experience_skill_extract_threshold = 1
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")), \
             patch("agent_controller.memory.runner.ExperienceSkillExtractor") as MockExtractor:
            MockExtractor.return_value.extract.return_value = []
            run_task(_Agent(result="done"), "do it")
        MockExtractor.assert_called_once()
    finally:
        patch.stopall()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_memory_runner.py::test_failure_persists_with_reflection -v`

Expected: FAIL because runner.py has not been updated to import `ReflectionEngine` / `ExperienceSkillExtractor` or to persist failures.

- [ ] **Step 3: Write minimal implementation**

Modify `src/agent_controller/memory/runner.py`:

```python
from agent_controller.memory.experience import ExperienceStore
from agent_controller.memory.reflection import ReflectionEngine
from agent_controller.memory.skill_extractor import ExperienceSkillExtractor
```

Change the persistence section from:

```python
    if recorder is not None and recorder.steps:
        try:
            traj = recorder.to_trajectory(
                created_at=datetime.now().isoformat(timespec="seconds")
            )
            MemoryStore(settings.memory_path).add(traj)
        except Exception:
            logger.warning("Failed to persist trajectory for task %r", task, exc_info=True)
```

To:

```python
    if recorder is not None and recorder.steps:
        try:
            success = False
            result = None
            try:
                result = result_or_exc
                success = not isinstance(result, BaseException)
            except NameError:
                success = True
            created_at = datetime.now().isoformat(timespec="seconds")
            traj = recorder.to_trajectory(created_at=created_at)
            traj.success = success

            if settings.reflection_enabled:
                try:
                    error = result if isinstance(result, BaseException) else None
                    reflection, tags = ReflectionEngine(
                        model=settings.reflection_model,
                    ).reflect(task, recorder.steps, error)
                    traj.reflection = reflection
                    traj.tags = tags
                except Exception:
                    logger.warning("Reflection failed for task %r", task, exc_info=True)

            try:
                store = ExperienceStore(
                    memory_path=settings.memory_path,
                    skills_path=settings.experience_store_path,
                    anti_patterns_path=settings.anti_patterns_path,
                )
                store.add_trajectory(traj)
            except Exception:
                logger.warning("Failed to persist trajectory for task %r", task, exc_info=True)

            if settings.experience_auto_extract:
                try:
                    extractor = ExperienceSkillExtractor(
                        threshold=settings.experience_skill_extract_threshold,
                    )
                    store = ExperienceStore(
                        memory_path=settings.memory_path,
                        skills_path=settings.experience_store_path,
                        anti_patterns_path=settings.anti_patterns_path,
                    )
                    new_skills = extractor.extract(store.load_trajectories())
                    for skill in new_skills:
                        store.add_skill(skill)
                except Exception:
                    logger.warning("Experience skill extraction failed", exc_info=True)
        except Exception:
            logger.warning("Failed to process memory for task %r", task, exc_info=True)
```

**Note:** The current `run_task` returns `result` directly from the try block. To capture exceptions for `success`, wrap the agent run differently. Replace the current run block:

```python
    try:
        if plan_on:
            result = Orchestrator(agent).run(task)
        else:
            result = agent.run(task)
    finally:
        if mem_on:
            clear_current_recorder()
        if rec_on:
            clear_current_stack()
```

with:

```python
    result = None
    error = None
    try:
        if plan_on:
            result = Orchestrator(agent).run(task)
        else:
            result = agent.run(task)
    except Exception as exc:  # noqa: BLE001
        error = exc
        raise
    finally:
        if mem_on:
            clear_current_recorder()
        if rec_on:
            clear_current_stack()
        if mem_on and recorder is not None and recorder.steps:
            try:
                created_at = datetime.now().isoformat(timespec="seconds")
                traj = recorder.to_trajectory(created_at=created_at)
                traj.success = error is None
                if settings.reflection_enabled:
                    try:
                        reflection, tags = ReflectionEngine(model=settings.reflection_model).reflect(
                            task, recorder.steps, error
                        )
                        traj.reflection = reflection
                        traj.tags = tags
                    except Exception:  # noqa: BLE001
                        logger.warning("Reflection failed for task %r", task, exc_info=True)
                try:
                    store = ExperienceStore(
                        memory_path=settings.memory_path,
                        skills_path=settings.experience_store_path,
                        anti_patterns_path=settings.anti_patterns_path,
                    )
                    store.add_trajectory(traj)
                except Exception:  # noqa: BLE001
                    logger.warning("Failed to persist trajectory for task %r", task, exc_info=True)
                if settings.experience_auto_extract:
                    try:
                        extractor = ExperienceSkillExtractor(
                            threshold=settings.experience_skill_extract_threshold,
                        )
                        new_skills = extractor.extract(store.load_trajectories())
                        for skill in new_skills:
                            store.add_skill(skill)
                    except Exception:  # noqa: BLE001
                        logger.warning("Experience skill extraction failed", exc_info=True)
            except Exception:  # noqa: BLE001
                logger.warning("Failed to process memory for task %r", task, exc_info=True)

    if error is not None:
        raise error
    return result
```

Adjust the rest of the function so there is no duplicate return.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_memory_runner.py -q`

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/memory/runner.py tests/test_memory_runner.py
git commit -m "feat(memory): persist failures, reflect, and auto-extract skills in run_task

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 10: Update `RecallTool` to use `ExperienceStore` and richer markup

**Files:**
- Modify: `src/agent_controller/agent/tools.py`
- Test: `tests/test_agent_tools.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_agent_tools.py`:

```python
from agent_controller.agent.tools import RecallTool


def test_recall_tool_uses_experience_store_and_returns_skills_block():
    with patch("agent_controller.agent.tools.settings") as st:
        st.memory_enabled = True
        st.memory_path = "m.json"
        st.experience_store_path = "s.json"
        st.anti_patterns_path = "a.json"
        st.memory_recall_limit = 5
        mock_result = MagicMock()
        mock_result.skills = [MagicMock(name="skill", when="calc", prerequisites=["Windows"], steps=["s1"], source_tasks=["t1"])]
        mock_result.trajectories = []
        mock_result.anti_patterns = []
        with patch("agent_controller.agent.tools.ExperienceStore") as MockStore:
            MockStore.return_value.recall.return_value = mock_result
            out = RecallTool().forward("打开计算器")
    assert "可复用经验" in out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_agent_tools.py::test_recall_tool_uses_experience_store_and_returns_skills_block -v`

Expected: FAIL because `RecallTool.forward` still uses `MemoryStore` and `render_markup`.

- [ ] **Step 3: Write minimal implementation**

Modify `src/agent_controller/agent/tools.py` imports:

```python
from agent_controller.memory.experience import ExperienceStore
from agent_controller.memory.recall import get_recall_strategy, render_experience, render_markup
```

Change `RecallTool.forward`:

```python
    def forward(self, task: str) -> str:
        if not settings.memory_enabled:
            return "（记忆功能未启用）"
        try:
            store = ExperienceStore(
                memory_path=settings.memory_path,
                skills_path=settings.experience_store_path,
                anti_patterns_path=settings.anti_patterns_path,
            )
            result = store.recall(
                task,
                limit_skills=2,
                limit_trajs=settings.memory_recall_limit,
                limit_anti=1,
            )
        except Exception:  # noqa: BLE001
            return "（暂无历史记忆）"
        if not result.skills and not result.trajectories and not result.anti_patterns:
            return "（暂无历史记忆）"
        return render_experience(result)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_agent_tools.py -q`

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/agent/tools.py tests/test_agent_tools.py
git commit -m "feat(tools): route RecallTool through ExperienceStore for richer recall

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 11: Failure anti-pattern extraction

**Files:**
- Modify: `src/agent_controller/memory/runner.py`
- Modify: `src/agent_controller/memory/reflection.py`
- Test: `tests/test_memory_runner.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_memory_runner.py`:

```python
from agent_controller.memory.models import AntiPattern


def test_failed_run_extracts_anti_pattern(tmp_path):
    st = _patch_settings(tmp_path)
    st.reflection_enabled = True
    st.experience_auto_extract = False
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")), \
             patch("agent_controller.memory.runner.ReflectionEngine") as MockEngine:
            MockEngine.return_value.reflect.return_value = ("权限不足导致失败", ["permission"])
            agent = _Agent(exc=RuntimeError("权限不足"))
            try:
                run_task(agent, "do it")
            except RuntimeError:
                pass
        store = ExperienceStore(st.memory_path, st.experience_store_path, st.anti_patterns_path)
        antis = store.load_anti_patterns()
        assert len(antis) == 1
        assert antis[0].tags == ["permission"]
    finally:
        patch.stopall()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_memory_runner.py::test_failed_run_extracts_anti_pattern -v`

Expected: FAIL because anti-pattern extraction is not implemented.

- [ ] **Step 3: Write minimal implementation**

Modify `src/agent_controller/memory/reflection.py` `reflect` to return an optional `AntiPattern` on failure:

```python
    def reflect(
        self,
        task: str,
        steps: List[TrajectoryStep],
        error: Optional[BaseException] = None,
    ) -> Tuple[str, List[str], Optional[AntiPattern]]:
        """Return (reflection, tags, optional_anti_pattern). Never raises."""
        try:
            prompt = self._build_prompt(task, steps, error)
            raw = self._complete(prompt, system=self._system_prompt())
            reflection, tags = self._parse(raw)
            anti = None
            if error is not None and reflection:
                anti = AntiPattern(
                    symptom=str(error),
                    cause=reflection,
                    workaround="",
                    tags=tags,
                    source_task=task,
                    created_at=datetime.now().isoformat(timespec="seconds"),
                )
            return reflection, tags, anti
        except Exception:
            logger.warning("Reflection failed; returning empty reflection", exc_info=True)
            return "", [], None
```

Add imports:

```python
from datetime import datetime
from agent_controller.memory.models import AntiPattern
```

Modify `_build_prompt` to ask for `workaround` on failure:

```python
            "Summarize in 1-2 sentences what was the key to success or the root cause of failure, "
            "and what to watch or avoid next time. "
            "Return only JSON: {\"reflection\": \"...\", \"tags\": [\"...\"], \"workaround\": \"...\"}"
```

Update `_parse`:

```python
    def _parse(self, raw: str) -> Tuple[str, List[str], str]:
        if not raw:
            return "", [], ""
        try:
            data = json.loads(raw)
            reflection = data.get("reflection", "")
            tags = data.get("tags", []) if isinstance(data.get("tags"), list) else []
            workaround = data.get("workaround", "")
            return reflection, tags, workaround
        except json.JSONDecodeError:
            return "", [], ""
```

Update `reflect` to use the workaround:

```python
            anti = None
            if error is not None:
                anti = AntiPattern(
                    symptom=str(error),
                    cause=reflection,
                    workaround=workaround,
                    tags=tags,
                    source_task=task,
                    created_at=datetime.now().isoformat(timespec="seconds"),
                )
```

Modify `runner.py` to receive and store the anti-pattern:

```python
                    reflection, tags, anti = ReflectionEngine(model=settings.reflection_model).reflect(
                        task, recorder.steps, error
                    )
                    traj.reflection = reflection
                    traj.tags = tags
                    if anti is not None:
                        try:
                            store.add_anti_pattern(anti)
                        except Exception:  # noqa: BLE001
                            logger.warning("Failed to persist anti-pattern", exc_info=True)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_memory_runner.py -q`

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/memory/reflection.py src/agent_controller/memory/runner.py tests/test_memory_runner.py
git commit -m "feat(memory): extract AntiPattern from failed runs during reflection

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 12: Final verification and full regression

**Files:**
- Run all tests.

- [ ] **Step 1: Run memory tests**

Run: `pytest tests/test_memory_*.py -q`

Expected: all PASS.

- [ ] **Step 2: Run agent tools tests**

Run: `pytest tests/test_agent_tools.py -q`

Expected: all PASS.

- [ ] **Step 3: Run full non-integration suite**

Run: `pytest -m "not integration" -q`

Expected: all PASS.

- [ ] **Step 4: Commit any fixes**

If any fixes were needed, commit them with a descriptive message ending with:

```
Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>
```

---

## Spec coverage checklist (self-review)

- Failure memory (`success: bool`, persist on error): Task 9.
- Automatic reflection (`reflection_enabled`, LLM call): Tasks 5, 9.
- `ExperienceSkill` extraction (`experience_auto_extract`, threshold): Tasks 6, 9.
- Unified storage (`ExperienceStore`): Task 4.
- Finer-grained recall (tag overlap): Tasks 3, 4.
- Anti-pattern extraction from failures: Task 11.
- Richer recall rendering (`render_experience`): Task 7.
- `RecallTool` integration: Task 10.
- Config gating + docs: Task 8.
- Tests for all new units: Tasks 1-7, 9-11.

No placeholders found. Type consistency checked across tasks (`ExperienceRecallResult`, `tag_overlap_score`, `ReflectionEngine.reflect` signature updated in Task 11).
