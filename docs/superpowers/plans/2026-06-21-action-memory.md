# 动作记忆层（v1 顾问式，重放就绪）实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让 Agent 自动记录成功任务的动作轨迹，并通过 `recall` 工具把历史轨迹注入给 LLM 参考（顾问式，LLM 自选），数据模型预留重放所需字段。

**Architecture:** 新增横切模块 `src/agent_controller/memory/`（models / store / recorder / recall / runner），与核心四层解耦。动作工具执行后把一步推进会话级 `TrajectoryRecorder`（经模块级 contextvar 暴露），外层 `run_task()` 负责起止与「仅成功落盘」。记忆全程 best-effort，任何失败不拖垮主任务。`memory_enabled=false` 可整体旁路。

**Tech Stack:** Python 3.10+（dataclass、contextvars、pathlib、json、datetime）、pydantic-settings、pytest。无新增第三方依赖。

---

## 背景：现有真实签名（实现时遵守）

- `ActionExecutor`（`action/executor.py`）：`click(x, y, button="left", clicks=1)`、`type_text(text, interval=0.01)`、`press_key(key)`、`hotkey(keys: List[str])`、`launch_app(name_or_path)`。
- `agent/tools.py` 现状（动作验证已接入）：模块顶部已 `from agent_controller.agent.verify import describe_change`、`from agent_controller.config import settings`、`from agent_controller.perception import _capture_screen, get_screen_representation`；已有 `_capture_or_none()` 与 `_verify_clause(before)`；4 个动作工具 `__init__` 都 `self.executor = _EXECUTOR`（模块级共享单例）。
- `ClickTool.forward(self, target) -> str`、`TypeTool.forward(self, target, text) -> str`、`PressTool.forward(self, key) -> str`、`LaunchAppTool.forward(self, app_name) -> str`。
- `verify.py`：`describe_change(before, after) -> str`，子句为 `"screen changed (action took effect)"` / `"screen unchanged (action may not have taken effect)"` / `"could not verify (screenshot failed)"`；底层 `compare.images_differ(before, after, threshold=0.02) -> bool`。
- `perception/window.py`：`get_active_window() -> WindowInfo`，`WindowInfo.title: str`。
- `config.py`：`Settings(BaseSettings)`，字段 snake_case、env 大写；现有布尔范例 `omniparser_enable_caption: bool = False`、`verify_actions: bool = True`。
- `cli.py`：`create_agent()` 用 `tools=[ScreenshotTool(), ClickTool(), TypeTool(), PressTool(), LaunchAppTool()]` 构造 `CodeAgent`；`main()` 调 `agent.run(args.task)`；`agent.tools` 是按名索引的 dict（见 `tests/test_cli.py`）。
- 测试约定：单测不触真实屏幕/模型；`agent.tools` 是 `{name: tool}` dict。

---

## 文件结构

| 文件 | 职责 | 增/改 |
|------|------|------|
| `src/agent_controller/memory/__init__.py` | 包入口（轻量导出） | 建 |
| `src/agent_controller/memory/models.py` | `TrajectoryStep` / `Trajectory` 数据类 + 序列化 | 建 |
| `src/agent_controller/memory/store.py` | `MemoryStore`：JSON 读/写/去重/上限 | 建 |
| `src/agent_controller/memory/recorder.py` | `TrajectoryRecorder` + contextvar set/get/clear | 建 |
| `src/agent_controller/memory/recall.py` | `recent_n` 召回策略 + `render_markup` | 建 |
| `src/agent_controller/memory/runner.py` | `run_task(agent, task)` | 建 |
| `src/agent_controller/agent/verify.py` | 增 `classify_change`，`describe_change` 复用之 | 改 |
| `src/agent_controller/agent/tools.py` | `_record_step` + 4 工具记录 + `RecallTool` | 改 |
| `src/agent_controller/config.py` | 3 个配置项 | 改 |
| `.env.example` / `.gitignore` | 配置示例 + 忽略 `memory/` | 改 |
| `src/agent_controller/cli.py` | 接 `run_task` + `RecallTool` + 提示语 | 改 |

---

### Task 1: config 增加记忆三项 + .env + gitignore

**Files:**
- Modify: `src/agent_controller/config.py`
- Modify: `.env.example`
- Modify: `.gitignore`
- Test: `tests/test_config.py`

- [ ] **Step 1: 追加失败测试**

在 `tests/test_config.py` 末尾追加：

```python
def test_memory_defaults():
    s = Settings()
    assert s.memory_enabled is True
    assert s.memory_path == "memory/trajectories.json"
    assert s.memory_recall_limit == 5
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_config.py::test_memory_defaults -v`
Expected: FAIL（`Settings` 无 `memory_enabled` 属性）

- [ ] **Step 3: 修改 config.py**

在 `Settings` 的「Action verification」段之后、「Logging」段之前插入：

```python
    # Action memory (record successful trajectories, recall on similar tasks)
    memory_enabled: bool = True
    memory_path: str = "memory/trajectories.json"
    memory_recall_limit: int = 5
```

- [ ] **Step 4: 修改 .env.example**

在 `VERIFY_ACTIONS=true` 之后追加：

```text

# 动作记忆：记录成功任务路径，相似任务时供 LLM 参考（true/false）
MEMORY_ENABLED=true
# 记忆库 JSON 路径
MEMORY_PATH=memory/trajectories.json
# recall 一次返回的历史轨迹条数上限
MEMORY_RECALL_LIMIT=5
```

- [ ] **Step 5: 修改 .gitignore**

在 `weights/` 段之后追加（记忆是运行期数据，不入库）：

```text

# Action memory (runtime data)
/memory/
```

- [ ] **Step 6: 运行确认通过**

Run: `python -m pytest tests/test_config.py -v`
Expected: PASS（全部）

- [ ] **Step 7: 提交**

```bash
git add src/agent_controller/config.py .env.example .gitignore tests/test_config.py
git commit -m "feat: config 增加动作记忆三项配置"
```

---

### Task 2: memory 数据模型

**Files:**
- Create: `src/agent_controller/memory/__init__.py`
- Create: `src/agent_controller/memory/models.py`
- Test: `tests/test_memory_models.py`

- [ ] **Step 1: 建包入口**

创建 `src/agent_controller/memory/__init__.py`：

```python
"""Action memory: record successful task trajectories and recall them."""
```

- [ ] **Step 2: 写失败测试**

创建 `tests/test_memory_models.py`：

```python
from agent_controller.memory.models import TrajectoryStep, Trajectory


def test_step_roundtrip_with_coords():
    step = TrajectoryStep(tool="click", target="btn_1", coords=(12, 34), outcome="changed")
    d = step.to_dict()
    assert d["coords"] == [12, 34]
    back = TrajectoryStep.from_dict(d)
    assert back == step
    assert back.coords == (12, 34)


def test_step_roundtrip_without_coords():
    step = TrajectoryStep(tool="press", key="enter")
    back = TrajectoryStep.from_dict(step.to_dict())
    assert back == step
    assert back.coords is None
    assert back.outcome == "unverified"


def test_trajectory_roundtrip():
    traj = Trajectory(
        task="open calc",
        app="Calculator",
        steps=[TrajectoryStep(tool="click", target="btn_1", coords=(1, 2), outcome="changed")],
        created_at="2026-06-21T10:00:00",
    )
    d = traj.to_dict()
    back = Trajectory.from_dict(d)
    assert back == traj
    assert back.steps[0].coords == (1, 2)
```

- [ ] **Step 3: 运行确认失败**

Run: `python -m pytest tests/test_memory_models.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 4: 实现 models.py**

创建 `src/agent_controller/memory/models.py`：

```python
"""Data model for recorded action trajectories.

A Trajectory is one successfully completed task: its description plus the
ordered steps that achieved it. Fields ``coords`` and ``outcome`` are recorded
now but unused in v1 — they make the model replay-ready for a future phase.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class TrajectoryStep:
    tool: str                                   # "click" | "type" | "press" | "launch_app"
    target: Optional[str] = None                # reference the LLM passed (ID/text/"x,y")
    text: Optional[str] = None                  # for "type"
    key: Optional[str] = None                   # for "press"
    app_name: Optional[str] = None              # for "launch_app"
    coords: Optional[Tuple[int, int]] = None    # resolved physical click point (replay hint)
    outcome: str = "unverified"                 # "changed" | "unchanged" | "unverified"

    def to_dict(self) -> dict:
        return {
            "tool": self.tool,
            "target": self.target,
            "text": self.text,
            "key": self.key,
            "app_name": self.app_name,
            "coords": list(self.coords) if self.coords is not None else None,
            "outcome": self.outcome,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TrajectoryStep":
        coords = d.get("coords")
        return cls(
            tool=d["tool"],
            target=d.get("target"),
            text=d.get("text"),
            key=d.get("key"),
            app_name=d.get("app_name"),
            coords=tuple(coords) if coords is not None else None,
            outcome=d.get("outcome", "unverified"),
        )


@dataclass
class Trajectory:
    task: str
    app: str = ""
    steps: List[TrajectoryStep] = field(default_factory=list)
    created_at: str = ""

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "app": self.app,
            "steps": [s.to_dict() for s in self.steps],
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Trajectory":
        return cls(
            task=d["task"],
            app=d.get("app", ""),
            steps=[TrajectoryStep.from_dict(s) for s in d.get("steps", [])],
            created_at=d.get("created_at", ""),
        )
```

- [ ] **Step 5: 运行确认通过**

Run: `python -m pytest tests/test_memory_models.py -v`
Expected: PASS

- [ ] **Step 6: 提交**

```bash
git add src/agent_controller/memory/__init__.py src/agent_controller/memory/models.py tests/test_memory_models.py
git commit -m "feat: 动作记忆数据模型 TrajectoryStep/Trajectory"
```

---

### Task 3: MemoryStore（JSON 读写/去重/上限）

**Files:**
- Create: `src/agent_controller/memory/store.py`
- Test: `tests/test_memory_store.py`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_memory_store.py`：

```python
from pathlib import Path

from agent_controller.memory.models import Trajectory, TrajectoryStep
from agent_controller.memory.store import MemoryStore, _MAX_ENTRIES


def _traj(task, created_at, app="A"):
    return Trajectory(task=task, app=app,
                      steps=[TrajectoryStep(tool="click", target="btn_1")],
                      created_at=created_at)


def test_missing_file_loads_empty(tmp_path):
    store = MemoryStore(str(tmp_path / "nope.json"))
    assert store.load() == []


def test_corrupt_file_loads_empty(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{ not json", encoding="utf-8")
    assert MemoryStore(str(p)).load() == []


def test_add_then_load_roundtrip(tmp_path):
    p = str(tmp_path / "mem.json")
    store = MemoryStore(p)
    store.add(_traj("t1", "2026-06-21T10:00:00"))
    loaded = store.load()
    assert len(loaded) == 1
    assert loaded[0].task == "t1"


def test_add_creates_parent_dirs(tmp_path):
    p = str(tmp_path / "nested" / "dir" / "mem.json")
    MemoryStore(p).add(_traj("t1", "2026-06-21T10:00:00"))
    assert Path(p).exists()


def test_same_task_replaced(tmp_path):
    p = str(tmp_path / "mem.json")
    store = MemoryStore(p)
    store.add(_traj("dup", "2026-06-21T10:00:00", app="old"))
    store.add(_traj("dup", "2026-06-21T11:00:00", app="new"))
    loaded = store.load()
    assert len(loaded) == 1
    assert loaded[0].app == "new"


def test_recent_sorted_desc_and_limited(tmp_path):
    p = str(tmp_path / "mem.json")
    store = MemoryStore(p)
    store.add(_traj("a", "2026-06-21T10:00:00"))
    store.add(_traj("b", "2026-06-21T12:00:00"))
    store.add(_traj("c", "2026-06-21T11:00:00"))
    recent = store.recent(limit=2)
    assert [t.task for t in recent] == ["b", "c"]


def test_cap_evicts_oldest(tmp_path):
    p = str(tmp_path / "mem.json")
    store = MemoryStore(p)
    for i in range(_MAX_ENTRIES + 5):
        # zero-padded so lexicographic == chronological
        store.add(_traj(f"task-{i:04d}", f"2026-06-21T00:{i // 60:02d}:{i % 60:02d}"))
    loaded = store.load()
    assert len(loaded) == _MAX_ENTRIES
    tasks = {t.task for t in loaded}
    assert "task-0000" not in tasks          # oldest evicted
    assert f"task-{_MAX_ENTRIES + 4:04d}" in tasks  # newest kept
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_memory_store.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 实现 store.py**

创建 `src/agent_controller/memory/store.py`：

```python
"""Persistent store for action trajectories (JSON file).

Best-effort: a missing or corrupt file reads as an empty store; callers wrap
writes so a failure never breaks the task being recorded. Bounded to
``_MAX_ENTRIES`` newest entries; adding a trajectory whose ``task`` already
exists replaces the older one (keep the latest successful path).
"""
import json
import logging
from pathlib import Path
from typing import List

from agent_controller.memory.models import Trajectory

logger = logging.getLogger(__name__)

_MAX_ENTRIES = 200


class MemoryStore:
    def __init__(self, path: str):
        self.path = Path(path)

    def load(self) -> List[Trajectory]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return [Trajectory.from_dict(d) for d in raw]
        except Exception:  # noqa: BLE001 - corrupt/unreadable → empty store
            logger.warning("Could not read memory store at %s; treating as empty", self.path)
            return []

    def add(self, traj: Trajectory) -> None:
        entries = [t for t in self.load() if t.task != traj.task]  # replace same-task
        entries.append(traj)
        entries.sort(key=lambda t: t.created_at)                   # oldest first
        if len(entries) > _MAX_ENTRIES:
            entries = entries[-_MAX_ENTRIES:]                      # keep newest
        self._save(entries)

    def recent(self, limit: int) -> List[Trajectory]:
        entries = self.load()
        entries.sort(key=lambda t: t.created_at, reverse=True)     # newest first
        return entries[:limit]

    def _save(self, entries: List[Trajectory]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = [t.to_dict() for t in entries]
        self.path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
```

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_memory_store.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/memory/store.py tests/test_memory_store.py
git commit -m "feat: MemoryStore JSON 读写、同任务替换、上限淘汰"
```

---

### Task 4: TrajectoryRecorder + contextvar

**Files:**
- Create: `src/agent_controller/memory/recorder.py`
- Test: `tests/test_memory_recorder.py`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_memory_recorder.py`：

```python
from agent_controller.memory.models import TrajectoryStep
from agent_controller.memory.recorder import (
    TrajectoryRecorder,
    get_current_recorder,
    set_current_recorder,
    clear_current_recorder,
)


def test_recorder_accumulates_and_builds_trajectory():
    rec = TrajectoryRecorder(task="t", app="App")
    rec.add_step(TrajectoryStep(tool="click", target="btn_1"))
    rec.add_step(TrajectoryStep(tool="type", target="input_1", text="hi"))
    traj = rec.to_trajectory(created_at="2026-06-21T10:00:00")
    assert traj.task == "t"
    assert traj.app == "App"
    assert traj.created_at == "2026-06-21T10:00:00"
    assert [s.tool for s in traj.steps] == ["click", "type"]


def test_contextvar_set_get_clear():
    assert get_current_recorder() is None
    rec = TrajectoryRecorder(task="t", app="")
    set_current_recorder(rec)
    assert get_current_recorder() is rec
    clear_current_recorder()
    assert get_current_recorder() is None
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_memory_recorder.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 实现 recorder.py**

创建 `src/agent_controller/memory/recorder.py`：

```python
"""Session-scoped trajectory recorder, exposed via a contextvar.

Action tools push a step onto the "current" recorder while a recorded run is
active. Outside a recorded run the current recorder is None and pushes are
no-ops, so tools stay usable (and tests stay untouched) without a run wrapper.
"""
from contextvars import ContextVar
from typing import List, Optional

from agent_controller.memory.models import Trajectory, TrajectoryStep

_current_recorder: ContextVar[Optional["TrajectoryRecorder"]] = ContextVar(
    "current_recorder", default=None
)


class TrajectoryRecorder:
    def __init__(self, task: str, app: str = ""):
        self.task = task
        self.app = app
        self.steps: List[TrajectoryStep] = []

    def add_step(self, step: TrajectoryStep) -> None:
        self.steps.append(step)

    def to_trajectory(self, created_at: str) -> Trajectory:
        return Trajectory(
            task=self.task, app=self.app, steps=list(self.steps), created_at=created_at
        )


def set_current_recorder(rec: Optional[TrajectoryRecorder]) -> None:
    _current_recorder.set(rec)


def get_current_recorder() -> Optional[TrajectoryRecorder]:
    return _current_recorder.get()


def clear_current_recorder() -> None:
    _current_recorder.set(None)
```

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_memory_recorder.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/memory/recorder.py tests/test_memory_recorder.py
git commit -m "feat: TrajectoryRecorder + 当前 recorder contextvar"
```

---

### Task 5: 召回策略 recent_n + render_markup

**Files:**
- Create: `src/agent_controller/memory/recall.py`
- Test: `tests/test_memory_recall.py`

> 可扩展点：`recent_n(store, task, limit)` 是 v1 默认策略（最近 N 条、不做语义排序）。未来新增 `similarity_n` / `embedding_n` 等同签名函数即可替换，调用方不变。

- [ ] **Step 1: 写失败测试**

创建 `tests/test_memory_recall.py`：

```python
from agent_controller.memory.models import Trajectory, TrajectoryStep
from agent_controller.memory.store import MemoryStore
from agent_controller.memory.recall import recent_n, render_markup


def _traj(task, created_at):
    return Trajectory(task=task, app="App",
                      steps=[TrajectoryStep(tool="click", target="btn_1", outcome="changed")],
                      created_at=created_at)


def test_recent_n_returns_newest_first_limited(tmp_path):
    store = MemoryStore(str(tmp_path / "m.json"))
    store.add(_traj("a", "2026-06-21T10:00:00"))
    store.add(_traj("b", "2026-06-21T12:00:00"))
    store.add(_traj("c", "2026-06-21T11:00:00"))
    got = recent_n(store, "anything", limit=2)
    assert [t.task for t in got] == ["b", "c"]


def test_render_markup_contains_task_and_steps():
    md = render_markup([_traj("open calc", "2026-06-21T10:00:00")])
    assert "open calc" in md
    assert "click" in md
    assert "btn_1" in md


def test_render_markup_empty_list():
    assert render_markup([]) == ""
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_memory_recall.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 实现 recall.py**

创建 `src/agent_controller/memory/recall.py`：

```python
"""Recall strategy + markup rendering for the recall tool.

v1 strategy ``recent_n``: return the newest N trajectories without semantic
ranking — the LLM reads the menu and self-selects what (if anything) to imitate.
Swap in a similarity/embedding strategy later with the same signature.
"""
from typing import List

from agent_controller.memory.models import Trajectory
from agent_controller.memory.store import MemoryStore


def recent_n(store: MemoryStore, task: str, limit: int) -> List[Trajectory]:
    # `task` is intentionally unused in v1 (LLM self-selects from the menu).
    return store.recent(limit)


def _step_line(i: int, step) -> str:
    parts = [f"{i}. {step.tool}"]
    if step.target is not None:
        parts.append(f"target={step.target!r}")
    if step.text is not None:
        parts.append(f"text={step.text!r}")
    if step.key is not None:
        parts.append(f"key={step.key!r}")
    if step.app_name is not None:
        parts.append(f"app={step.app_name!r}")
    parts.append(f"-> {step.outcome}")
    return "   " + " ".join(parts)


def render_markup(trajectories: List[Trajectory]) -> str:
    """Render trajectories as a readable block for the LLM to learn from."""
    blocks = []
    for traj in trajectories:
        lines = [f"## 历史任务: {traj.task}"]
        if traj.app:
            lines.append(f"# 窗口: {traj.app}")
        for i, step in enumerate(traj.steps, start=1):
            lines.append(_step_line(i, step))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
```

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_memory_recall.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/memory/recall.py tests/test_memory_recall.py
git commit -m "feat: 召回策略 recent_n + 轨迹 markup 渲染"
```

---

### Task 6: verify.py 增 classify_change（重放就绪的结论分类）

**Files:**
- Modify: `src/agent_controller/agent/verify.py`
- Test: `tests/test_verify.py`

把「是否变化」的判定抽成 `classify_change`（返回 `changed`/`unchanged`/`unverified`），`describe_change` 复用它生成面向 LLM 的子句。记录步骤时存这个分类词作为 `outcome`。

- [ ] **Step 1: 追加失败测试**

在 `tests/test_verify.py` 末尾追加：

```python
from agent_controller.agent.verify import classify_change


def test_classify_change_changed():
    assert classify_change(_img("white"), _img("black")) == "changed"


def test_classify_change_unchanged():
    assert classify_change(_img("white"), _img("white")) == "unchanged"


def test_classify_change_unverified_on_none():
    assert classify_change(_img("white"), None) == "unverified"
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_verify.py -v`
Expected: FAIL（`classify_change` 不存在）

- [ ] **Step 3: 修改 verify.py**

把 `verify.py` 的 `describe_change` 整体替换为以下内容（新增 `classify_change`，`describe_change` 复用之；面向 LLM 的子句字符串保持不变以兼容既有测试）：

```python
def classify_change(
    before: Optional[Image.Image], after: Optional[Image.Image]
) -> str:
    """Classify a before/after pair as 'changed' / 'unchanged' / 'unverified'.

    Best-effort: a missing image or a comparison error yields 'unverified'
    rather than raising. This is the machine-readable counterpart to
    ``describe_change`` and is what gets recorded as a step's outcome.
    """
    if before is None or after is None:
        return "unverified"
    try:
        return "changed" if images_differ(before, after) else "unchanged"
    except Exception:  # noqa: BLE001 - verification is best-effort
        return "unverified"


_CLAUSE = {
    "changed": "screen changed (action took effect)",
    "unchanged": "screen unchanged (action may not have taken effect)",
    "unverified": "could not verify (screenshot failed)",
}


def describe_change(
    before: Optional[Image.Image], after: Optional[Image.Image]
) -> str:
    """Return a clause describing whether the screen changed.

    Either image being None (e.g. a screenshot failure) yields a
    "could not verify" clause rather than raising — verification is
    best-effort and must never mask the fact that the action ran.
    """
    return _CLAUSE[classify_change(before, after)]
```

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_verify.py -v`
Expected: PASS（含原有 3 个 describe_change 测试 + 新 3 个）

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/agent/verify.py tests/test_verify.py
git commit -m "feat: verify 增 classify_change，describe_change 复用之"
```

---

### Task 7: 动作工具记录步骤

**Files:**
- Modify: `src/agent_controller/agent/tools.py`
- Test: `tests/test_agent_tools.py`

各动作工具执行后，把一步推进「当前 recorder」（无 recorder 时静默跳过）。click/type 复用动作验证的 `after` 截图同时算出 `outcome`。

- [ ] **Step 1: 追加失败测试**

在 `tests/test_agent_tools.py` 末尾追加（顶部已 import `patch/MagicMock/Image/UIElement/MarkedElement`、`ClickTool/TypeTool/PressTool/LaunchAppTool`）：

```python
from agent_controller.memory.recorder import (
    TrajectoryRecorder, set_current_recorder, clear_current_recorder,
)


def test_click_records_step_with_outcome():
    tool = ClickTool()
    rec = TrajectoryRecorder(task="t", app="")
    set_current_recorder(rec)
    try:
        with patch.object(tool, "executor"), \
             patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
             patch("agent_controller.agent.tools._capture_screen",
                   side_effect=[Image.new("RGB", (40, 40), "white"),
                                Image.new("RGB", (40, 40), "black")]), \
             patch("agent_controller.agent.tools.settings") as st:
            st.verify_actions = True
            tool.forward("btn_1")
    finally:
        clear_current_recorder()
    assert len(rec.steps) == 1
    step = rec.steps[0]
    assert step.tool == "click"
    assert step.target == "btn_1"
    assert step.coords == (20, 20)        # bbox (10,10,20,20) center
    assert step.outcome == "changed"


def test_press_records_step_without_recorder_is_noop():
    # No recorder set → forward must not raise and must not record anywhere.
    tool = PressTool()
    with patch.object(tool, "executor"):
        result = tool.forward("enter")
    assert "Pressed" in result


def test_launch_app_records_step_when_recorder_active():
    tool = LaunchAppTool()
    rec = TrajectoryRecorder(task="t", app="")
    set_current_recorder(rec)
    try:
        with patch.object(tool, "executor"):
            tool.forward("calc")
    finally:
        clear_current_recorder()
    assert len(rec.steps) == 1
    assert rec.steps[0].tool == "launch_app"
    assert rec.steps[0].app_name == "calc"
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_agent_tools.py -v`
Expected: FAIL（导入 `agent_controller.agent.tools._record_step` 相关名缺失 / 工具未记录步骤）

- [ ] **Step 3: 修改 tools.py — 顶部新增 import 与 helper**

在 `tools.py` 顶部 import 区，把验证 import 行改为同时引入 `classify_change`，并新增 memory import：

```python
from agent_controller.agent.verify import classify_change, describe_change
from agent_controller.memory.models import TrajectoryStep
from agent_controller.memory.recorder import get_current_recorder
```

在 `_verify_clause` 定义之后新增：

```python
def _record_step(step: TrajectoryStep) -> None:
    """Push a step onto the current recorder, if a recorded run is active.

    Best-effort: no recorder (e.g. outside run_task, or in tests) is a no-op,
    and a recording failure must never break the action that just ran.
    """
    rec = get_current_recorder()
    if rec is None:
        return
    try:
        rec.add_step(step)
    except Exception:  # noqa: BLE001 - recording must never fail the action
        pass
```

- [ ] **Step 4: 修改 tools.py — ClickTool.forward**

替换 `ClickTool.forward` 为：

```python
    def forward(self, target: str) -> str:
        rep = get_screen_representation()
        resolved = rep.resolve(target)
        if resolved is None:
            return f"Error: could not resolve target '{target}'"
        x, y, w, h = resolved.element.bbox
        cx = x + w // 2
        cy = y + h // 2

        before = _capture_or_none() if settings.verify_actions else None
        self.executor.click(cx, cy)
        msg = f"Clicked target '{target}' at ({cx}, {cy})"
        outcome = "unverified"
        if settings.verify_actions:
            after = _capture_or_none()
            msg += "; " + describe_change(before, after)
            outcome = classify_change(before, after)
        _record_step(TrajectoryStep(tool="click", target=target, coords=(cx, cy), outcome=outcome))
        return msg
```

- [ ] **Step 5: 修改 tools.py — TypeTool.forward**

替换 `TypeTool.forward` 为：

```python
    def forward(self, target: str, text: str) -> str:
        rep = get_screen_representation()
        resolved = rep.resolve(target)
        if resolved is None:
            return f"Error: could not resolve target '{target}'"
        x, y, w, h = resolved.element.bbox
        cx = x + w // 2
        cy = y + h // 2

        before = _capture_or_none() if settings.verify_actions else None
        self.executor.click(cx, cy)
        self.executor.type_text(text)
        msg = f"Typed '{text}' into target '{target}' at ({cx}, {cy})"
        outcome = "unverified"
        if settings.verify_actions:
            after = _capture_or_none()
            msg += "; " + describe_change(before, after)
            outcome = classify_change(before, after)
        _record_step(TrajectoryStep(tool="type", target=target, text=text, coords=(cx, cy), outcome=outcome))
        return msg
```

- [ ] **Step 6: 修改 tools.py — PressTool.forward 与 LaunchAppTool.forward**

在 `PressTool.forward` 的 `return f"Pressed key '{key}'"` 之前插入：

```python
        _record_step(TrajectoryStep(tool="press", key=key))
```

在 `LaunchAppTool.forward` 的 `return f"Launched application '{app_name}'"` 之前插入：

```python
        _record_step(TrajectoryStep(tool="launch_app", app_name=app_name))
```

> 注：`_verify_clause` 不再被 click/type 使用（已内联以同时取 outcome），但保留该函数无害；如要 DRY 可删除它——删除前确认无其它引用（`grep _verify_clause`）。本计划保留，避免扩大改动面。

- [ ] **Step 7: 运行确认通过**

Run: `python -m pytest tests/test_agent_tools.py -v`
Expected: PASS（原 7 个 + 新 3 个；原 `test_click_appends_change_report_when_verify_on` 仍调 `_capture_screen` 两次、仍含 "screen changed"）

- [ ] **Step 8: 提交**

```bash
git add src/agent_controller/agent/tools.py tests/test_agent_tools.py
git commit -m "feat: 动作工具执行后记录轨迹步骤（含 coords/outcome）"
```

---

### Task 8: RecallTool

**Files:**
- Modify: `src/agent_controller/agent/tools.py`
- Test: `tests/test_agent_tools.py`

- [ ] **Step 1: 追加失败测试**

在 `tests/test_agent_tools.py` 末尾追加：

```python
from agent_controller.agent.tools import RecallTool


def test_recall_tool_name():
    assert RecallTool().name == "recall"


def test_recall_disabled_returns_notice():
    tool = RecallTool()
    with patch("agent_controller.agent.tools.settings") as st:
        st.memory_enabled = False
        out = tool.forward("任何任务")
    assert "未启用" in out


def test_recall_empty_store_returns_notice(tmp_path):
    tool = RecallTool()
    with patch("agent_controller.agent.tools.settings") as st:
        st.memory_enabled = True
        st.memory_path = str(tmp_path / "empty.json")
        st.memory_recall_limit = 5
        out = tool.forward("任何任务")
    assert "暂无历史记忆" in out


def test_recall_returns_markup_for_stored(tmp_path):
    from agent_controller.memory.models import Trajectory, TrajectoryStep
    from agent_controller.memory.store import MemoryStore
    p = str(tmp_path / "m.json")
    MemoryStore(p).add(Trajectory(
        task="open calc", app="Calculator",
        steps=[TrajectoryStep(tool="click", target="btn_1", outcome="changed")],
        created_at="2026-06-21T10:00:00"))
    tool = RecallTool()
    with patch("agent_controller.agent.tools.settings") as st:
        st.memory_enabled = True
        st.memory_path = p
        st.memory_recall_limit = 5
        out = tool.forward("open calc")
    assert "open calc" in out
    assert "btn_1" in out
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_agent_tools.py -v`
Expected: FAIL（`RecallTool` 不存在）

- [ ] **Step 3: 修改 tools.py — 新增 import 与 RecallTool**

在 memory import 区追加：

```python
from agent_controller.memory.store import MemoryStore
from agent_controller.memory.recall import recent_n, render_markup
```

在 `ScreenshotTool` 之后（或文件末尾工具类区）新增：

```python
class RecallTool(Tool):
    name = "recall"
    description = "查询是否有相似历史任务的成功操作路径，返回历史轨迹供参考。开始新任务前可先调用。"
    inputs = {
        "task": {
            "type": "string",
            "description": "当前任务描述",
        }
    }
    output_type = "string"

    def forward(self, task: str) -> str:
        if not settings.memory_enabled:
            return "（记忆功能未启用）"
        try:
            trajs = recent_n(
                MemoryStore(settings.memory_path), task, settings.memory_recall_limit
            )
        except Exception:  # noqa: BLE001 - recall is best-effort
            return "（暂无历史记忆）"
        if not trajs:
            return "（暂无历史记忆）"
        return render_markup(trajs)
```

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_agent_tools.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/agent/tools.py tests/test_agent_tools.py
git commit -m "feat: RecallTool 召回历史轨迹供 LLM 参考"
```

---

### Task 9: run_task 包装（仅成功落盘）

**Files:**
- Create: `src/agent_controller/memory/runner.py`
- Test: `tests/test_memory_runner.py`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_memory_runner.py`：

```python
from unittest.mock import patch, MagicMock

from agent_controller.memory.runner import run_task
from agent_controller.memory.store import MemoryStore


class _Agent:
    def __init__(self, result=None, exc=None):
        self.result = result
        self.exc = exc
        self.calls = 0

    def run(self, task):
        self.calls += 1
        if self.exc:
            raise self.exc
        return self.result


def _patch_settings(tmp_path, enabled=True):
    st = patch("agent_controller.memory.runner.settings").start()
    st.memory_enabled = enabled
    st.memory_path = str(tmp_path / "m.json")
    return st


def test_success_persists_one_trajectory(tmp_path):
    st = _patch_settings(tmp_path)
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")):
            agent = _Agent(result="done")
            out = run_task(agent, "do it")
        assert out == "done"
        loaded = MemoryStore(st.memory_path).load()
        assert len(loaded) == 1
        assert loaded[0].task == "do it"
        assert loaded[0].app == "App"
    finally:
        patch.stopall()


def test_failure_does_not_persist(tmp_path):
    st = _patch_settings(tmp_path)
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")):
            agent = _Agent(exc=RuntimeError("boom"))
            try:
                run_task(agent, "do it")
            except RuntimeError:
                pass
        assert MemoryStore(st.memory_path).load() == []
    finally:
        patch.stopall()


def test_disabled_bypasses_recording(tmp_path):
    st = _patch_settings(tmp_path, enabled=False)
    try:
        agent = _Agent(result="done")
        out = run_task(agent, "do it")
        assert out == "done"
        assert agent.calls == 1
        # store file never created
        from pathlib import Path
        assert not Path(st.memory_path).exists()
    finally:
        patch.stopall()


def test_recorder_cleared_after_run(tmp_path):
    _patch_settings(tmp_path)
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")):
            run_task(_Agent(result="ok"), "t")
        from agent_controller.memory.recorder import get_current_recorder
        assert get_current_recorder() is None
    finally:
        patch.stopall()
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_memory_runner.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 实现 runner.py**

创建 `src/agent_controller/memory/runner.py`：

```python
"""Run a task with action-memory recording.

Wraps ``agent.run(task)``: a session recorder collects the steps the tools
execute, and on SUCCESS the trajectory is persisted. Failures propagate and
are not recorded (only successful paths are remembered). All persistence is
best-effort — a store failure never masks a completed task.
"""
import logging
from datetime import datetime

from agent_controller.config import settings
from agent_controller.memory.recorder import (
    TrajectoryRecorder,
    set_current_recorder,
    clear_current_recorder,
)
from agent_controller.memory.store import MemoryStore
from agent_controller.perception.window import get_active_window

logger = logging.getLogger(__name__)


def run_task(agent, task: str):
    """Run ``task`` on ``agent``, recording the trajectory on success."""
    if not settings.memory_enabled:
        return agent.run(task)

    try:
        app = get_active_window().title
    except Exception:  # noqa: BLE001 - context is optional
        app = ""

    rec = TrajectoryRecorder(task=task, app=app)
    set_current_recorder(rec)
    try:
        result = agent.run(task)
    finally:
        clear_current_recorder()

    try:
        traj = rec.to_trajectory(created_at=datetime.now().isoformat(timespec="seconds"))
        MemoryStore(settings.memory_path).add(traj)
    except Exception:  # noqa: BLE001 - recording must never break the task
        logger.warning("Failed to persist trajectory for task %r", task, exc_info=True)

    return result
```

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_memory_runner.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/memory/runner.py tests/test_memory_runner.py
git commit -m "feat: run_task 包装，成功任务落盘轨迹"
```

---

### Task 10: cli 接线（run_task + RecallTool + 提示语）

**Files:**
- Modify: `src/agent_controller/cli.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: 追加失败测试**

在 `tests/test_cli.py` 末尾追加：

```python
def test_create_agent_has_recall_tool():
    agent = create_agent()
    assert "recall" in set(agent.tools.keys())
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_cli.py -v`
Expected: FAIL（无 recall 工具）

- [ ] **Step 3: 修改 cli.py**

把 import 区的工具导入改为包含 `RecallTool`：

```python
from agent_controller.agent.tools import (
    ClickTool,
    LaunchAppTool,
    PressTool,
    RecallTool,
    ScreenshotTool,
    TypeTool,
)
from agent_controller.config import settings
from agent_controller.memory.runner import run_task
```

把 `INSTRUCTIONS` 的工作流程第 1 点改为（新增 recall 引导）：

```python
INSTRUCTIONS = """你是一名桌面操控助手。你可以通过截图观察屏幕，并通过鼠标、键盘操作电脑。

工作流程：
1. 开始任务前，先调用 recall(task) 查看是否有相似历史任务的成功路径，有则参考、无则正常进行。
2. 操作前先调用 screenshot() 观察当前屏幕，它会返回带 ID 的元素列表。
3. 点击或输入时，优先使用元素 ID（如 btn_1）；找不到时可用文本标签或 "x,y" 坐标。
4. 每次操作后再次截图确认结果，必要时重试。
5. 完成任务后用 final_answer() 返回结果。
"""
```

把 `create_agent` 的 `tools` 列表加入 `RecallTool()`：

```python
    tools = [
        RecallTool(),
        ScreenshotTool(),
        ClickTool(),
        TypeTool(),
        PressTool(),
        LaunchAppTool(),
    ]
```

把 `main()` 的 `result = agent.run(args.task)` 改为：

```python
    result = run_task(agent, args.task)
```

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_cli.py -v`
Expected: PASS

- [ ] **Step 5: 全量回归**

Run: `python -m pytest -m "not integration" -q`
Expected: PASS（全部单测）

- [ ] **Step 6: 提交**

```bash
git add src/agent_controller/cli.py tests/test_cli.py
git commit -m "feat: cli 接入 run_task 与 recall 工具、提示语引导召回"
```

---

### Task 11: 文档更新

**Files:**
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-06-18-desktop-agent-design.md`
- Modify: `CLAUDE.md`

- [ ] **Step 1: README 配置表追加三行**

在配置项表格（`VERIFY_ACTIONS` 行）之后追加：

```markdown
| `MEMORY_ENABLED` | `true` | 记录成功任务路径，相似任务时供 LLM 参考 |
| `MEMORY_PATH` | `memory/trajectories.json` | 记忆库 JSON 路径 |
| `MEMORY_RECALL_LIMIT` | `5` | recall 一次返回的历史轨迹条数上限 |
```

- [ ] **Step 2: README 路线图勾选**

把：

```markdown
- [ ] 动作记忆层（记录成功路径，相似任务复用）
```

替换为：

```markdown
- [x] 动作记忆层 v1（记录成功路径 + recall 工具顾问式召回；重放就绪，待下期）
```

> 若 README 路线图中该行文案不同，按语义找到「动作记忆层」一行替换为上面的已完成版本。

- [ ] **Step 3: 设计文档 §8.2 勾选**

在 `docs/superpowers/specs/2026-06-18-desktop-agent-design.md` 把：

```markdown
- [ ] Action Memory 记忆层
```

替换为：

```markdown
- [x] Action Memory 记忆层 v1（2026-06-21）：成功任务自动记录轨迹，`recall` 工具顾问式召回供 LLM 参考；数据模型重放就绪（`coords`/`outcome`），重放留作下期。由 `MEMORY_ENABLED` 控制。
```

- [ ] **Step 4: CLAUDE.md 补充约定**

在「Cross-file conventions / 约定」区追加一条：

```markdown
- **动作记忆（best-effort 横切层）.** `memory/` 与核心四层解耦：动作工具执行后经 `get_current_recorder()` 把 `TrajectoryStep`（含 `coords`/`outcome`）推进会话级 recorder；`run_task()`（`memory/runner.py`）在 `agent.run` 成功后把整条 `Trajectory` 落盘到 `MEMORY_PATH`，失败 run 不记录。`recall` 工具按 `recent_n` 策略返回最近 N 条供 LLM 自选。召回策略/存储后端/重放均为可替换缝（见设计文档 §7）。memory 任何失败都不拖垮主任务，`MEMORY_ENABLED=false` 整体旁路。
```

- [ ] **Step 5: 提交**

```bash
git add README.md docs/superpowers/specs/2026-06-18-desktop-agent-design.md CLAUDE.md
git commit -m "docs: 记录动作记忆层 v1（MEMORY_ENABLED）"
```

---

## 自我审查

### Spec 覆盖检查

| 设计文档要求 | 对应 Task |
|--------------|-----------|
| §2 模块 models/store/recorder/recall/runner | Task 2/3/4/5/9 |
| §2 tools 新增 RecallTool + 动作工具记录 | Task 7/8 |
| §2 cli 接 run_task | Task 10 |
| §3 数据模型（coords/outcome 重放就绪） | Task 2，写入于 Task 7 |
| §4.1 记录流（仅成功、finally 清理） | Task 9 |
| §4.2 召回（recent_n、LLM 自选、软提示） | Task 5/8 |
| §4.3 提示语引导 recall | Task 10 |
| §5 配置三项 + .env + gitignore | Task 1 |
| §6.1 best-effort 隔离 | Task 3/7/8/9（try 吞错 + recorder None no-op） |
| §6.2 去重替换 + 上限淘汰 | Task 3 |
| §6.3 隐私（可关闭 + 文档） | Task 1（开关）/Task 11（文档） |
| §7 可扩展缝（策略/存储/重放） | Task 5（策略函数）/Task 3（Store 封装）/Task 2（字段就绪）+ Task 11 文档 |
| §8 测试 | 各 Task 的 TDD 步骤 |

### Placeholder 扫描
无 TBD/TODO；每个改代码步骤均给出完整代码与确切命令。

### 类型一致性
- `TrajectoryStep` / `Trajectory` 字段与 `to_dict`/`from_dict`：Task 2 定义，Task 3/4/5/7/9 一致使用。
- `MemoryStore.add(traj)` / `load()` / `recent(limit)`：Task 3 定义，Task 5/8/9 一致调用。
- `recent_n(store, task, limit)` / `render_markup(trajs)`：Task 5 定义，Task 8 调用。
- `classify_change(before, after) -> str` / `describe_change(before, after) -> str`：Task 6 定义，Task 7 调用。
- `get_current_recorder()` / `set_current_recorder()` / `clear_current_recorder()` / `TrajectoryRecorder(task, app)` / `add_step(step)` / `to_trajectory(created_at)`：Task 4 定义，Task 7/9 一致使用。
- `run_task(agent, task)`：Task 9 定义，Task 10 调用。
- `RecallTool` 工具名 `recall`：Task 8 定义，Task 10 注册并断言。

### 风险备注
- **循环依赖**：`tools.py` 模块级 import `memory.models`/`memory.recorder`/`memory.store`/`memory.recall`；这些只依赖 `memory.models`（无外依赖）与彼此，不反向依赖 `agent`。`runner.py` 依赖 `config`/`memory.*`/`perception.window`，均无环。
- **既有测试兼容**：Task 6 保持 `describe_change` 子句字符串不变；Task 7 保持 click/type 在 `verify_actions` 开/关下的返回串与 `_capture_screen` 调用次数不变（原 `test_agent_tools.py` 两个验证测试仍绿）。
- **`_verify_clause` 变为未使用**：Task 7 内联后该函数不再被调用；计划选择保留以缩小改动面，注明可后续删除。
- **时间戳**：`run_task` 用 `datetime.now().isoformat(timespec="seconds")`；store 按 `created_at` 字符串排序（ISO 8601 字典序即时序）。测试中显式传固定时间戳，保证确定性。
