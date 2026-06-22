# 动作记忆层 v2：语义召回实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把动作记忆 recall 从固定的「最近 N 条」升级为可配置的语义召回（字符 bigram + Jaccard），让 LLM 优先看到与当前任务最相似的历史成功路径。

**Architecture:** 新增纯 Python 相似度模块与 `similarity_n` 召回策略；通过统一选择器 `get_recall_strategy()` 让 `RecallTool` 按配置调用；保留 `recent_n` 作为可回退策略。所有改动集中在 `memory/` 子模块内部，不影响记录、存储、recovery 等其它关注点。

**Tech Stack:** Python 3.x, pytest, 项目内 Settings（pydantic-settings）。零新增第三方依赖。

---

## 文件结构

| 文件 | 变更 | 说明 |
|------|------|------|
| `src/agent_controller/memory/similarity.py` | 新建 | `task_similarity(a, b) -> float`，字符 bigram + Jaccard |
| `tests/test_memory_similarity.py` | 新建 | 相似度函数单元测试 |
| `src/agent_controller/memory/recall.py` | 修改 | 新增 `similarity_n`、`get_recall_strategy`；保留 `recent_n`、`render_markup` |
| `tests/test_memory_recall.py` | 修改 | 追加 `similarity_n` 与选择器测试 |
| `src/agent_controller/config.py` | 修改 | 新增 `memory_recall_strategy` |
| `.env.example` | 修改 | 追加 `MEMORY_RECALL_STRATEGY` 示例 |
| `src/agent_controller/agent/tools.py` | 修改 | `RecallTool` 改由 `get_recall_strategy()` 选择策略 |
| `docs/superpowers/specs/2026-06-21-action-memory-design.md` | 修改 | 同步状态并指向 v2 设计文档 |
| `README.md` | 修改 | 配置表追加 `MEMORY_RECALL_STRATEGY`；路线图追加 v2 语义召回并勾选 |
| `CLAUDE.md` | 修改 | memory 层约定追加策略配置说明 |

---

### Task 1: 实现任务相似度函数 `task_similarity`

**Files:**
- Create: `src/agent_controller/memory/similarity.py`
- Test: `tests/test_memory_similarity.py`

- [ ] **Step 1: 写失败测试**

在 `tests/test_memory_similarity.py` 写入：

```python
from agent_controller.memory.similarity import task_similarity


def test_identical_tasks_have_similarity_one():
    assert task_similarity("打开计算器", "打开计算器") == 1.0


def test_partial_overlap_has_intermediate_similarity():
    score = task_similarity("打开计算器", "打开计算机")
    assert 0.0 < score < 1.0


def test_no_overlap_returns_zero():
    assert task_similarity("abc", "xyz") == 0.0


def test_empty_string_returns_zero():
    assert task_similarity("", "打开计算器") == 0.0


def test_single_character_returns_zero():
    assert task_similarity("a", "打开计算器") == 0.0
    assert task_similarity("打开计算器", "a") == 0.0


def test_one_character_difference_still_high():
    score = task_similarity("打开计算器，计算1加1", "打开计算器，计算2加1")
    assert score > 0.8
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/test_memory_similarity.py -v`

Expected: 6 个 `ImportError` / `ModuleNotFoundError`（`similarity` 模块不存在）。

- [ ] **Step 3: 实现最小代码**

创建 `src/agent_controller/memory/similarity.py`：

```python
"""Semantic similarity for task recall.

Zero-dependency character bigram + Jaccard. Works for Chinese without
segmentation and stays fully offline.
"""


def _bigrams(text: str) -> set:
    """Return the set of overlapping 2-character tokens."""
    return {text[i : i + 2] for i in range(len(text) - 1)}


def task_similarity(a: str, b: str) -> float:
    """Jaccard similarity between the character bigram sets of ``a`` and ``b``.

    Returns ``0.0`` when either input is not a string or cannot form any bigram
    (empty or single character).
    """
    if not isinstance(a, str) or not isinstance(b, str):
        return 0.0
    grams_a = _bigrams(a)
    grams_b = _bigrams(b)
    if not grams_a or not grams_b:
        return 0.0
    intersection = len(grams_a & grams_b)
    union = len(grams_a | grams_b)
    return intersection / union
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/test_memory_similarity.py -v`

Expected: 6 passed.

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/memory/similarity.py tests/test_memory_similarity.py
git commit -m "feat(memory): 任务语义相似度（bigram + Jaccard）"
```

---

### Task 2: 实现 `similarity_n` 召回策略与 `get_recall_strategy` 选择器

**Files:**
- Modify: `src/agent_controller/memory/recall.py`
- Test: `tests/test_memory_recall.py`

- [ ] **Step 1: 写失败测试**

在 `tests/test_memory_recall.py` 追加：

```python
from agent_controller.memory.recall import (
    get_recall_strategy,
    recent_n,
    render_markup,
    similarity_n,
)
from agent_controller.memory.similarity import task_similarity


def _traj(task, created_at):
    return Trajectory(
        task=task,
        app="App",
        steps=[TrajectoryStep(tool="click", target="btn_1", outcome="changed")],
        created_at=created_at,
    )


def test_similarity_n_orders_most_relevant_first(tmp_path):
    store = MemoryStore(str(tmp_path / "m.json"))
    store.add(_traj("打开计算器", "2026-06-21T10:00:00"))
    store.add(_traj("打开记事本", "2026-06-21T11:00:00"))
    got = similarity_n(store, "打开计算器", limit=1)
    assert [t.task for t in got] == ["打开计算器"]


def test_similarity_n_filters_zero_overlap(tmp_path):
    store = MemoryStore(str(tmp_path / "m.json"))
    store.add(_traj("打开计算器", "2026-06-21T10:00:00"))
    store.add(_traj("abc xyz", "2026-06-21T11:00:00"))
    got = similarity_n(store, "打开计算器", limit=5)
    assert [t.task for t in got] == ["打开计算器"]


def test_similarity_n_tiebreaks_by_newest_first(tmp_path):
    store = MemoryStore(str(tmp_path / "m.json"))
    store.add(_traj("打开计算器", "2026-06-21T10:00:00"))
    store.add(_traj("打开计算器", "2026-06-21T12:00:00"))
    got = similarity_n(store, "打开计算器", limit=5)
    assert [t.created_at for t in got] == ["2026-06-21T12:00:00", "2026-06-21T10:00:00"]


def test_get_recall_strategy_returns_recent():
    assert get_recall_strategy("recent") is recent_n


def test_get_recall_strategy_returns_similarity():
    assert get_recall_strategy("similarity") is similarity_n


def test_get_recall_strategy_unknown_fallback_similarity():
    assert get_recall_strategy("unknown") is similarity_n
```

同时把文件顶部现有导入：

```python
from agent_controller.memory.recall import recent_n, render_markup
```

改为：

```python
from agent_controller.memory.recall import (
    get_recall_strategy,
    recent_n,
    render_markup,
    similarity_n,
)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/test_memory_recall.py::test_similarity_n_orders_most_relevant_first tests/test_memory_recall.py::test_get_recall_strategy_returns_recent -v`

Expected: `NameError` / `ImportError`（`similarity_n`、`get_recall_strategy` 未定义）。

- [ ] **Step 3: 实现最小代码**

完整替换 `src/agent_controller/memory/recall.py` 为：

```python
"""Recall strategy + markup rendering for the recall tool.

Provides pluggable recall strategies with the same signature
``(store, task, limit) -> List[Trajectory]``:

- ``recent_n``: v1 behavior, newest N trajectories without ranking.
- ``similarity_n``: v2 behavior, rank by character-bigram Jaccard similarity.

The active strategy is selected by ``get_recall_strategy`` from settings.
"""
import logging
from typing import Callable, List, Optional

from agent_controller.config import settings
from agent_controller.memory.models import Trajectory
from agent_controller.memory.similarity import task_similarity
from agent_controller.memory.store import MemoryStore

logger = logging.getLogger(__name__)


def recent_n(store: MemoryStore, task: str, limit: int) -> List[Trajectory]:
    # `task` is intentionally unused in recent_n (LLM self-selects from the menu).
    return store.recent(limit)


def similarity_n(store: MemoryStore, task: str, limit: int) -> List[Trajectory]:
    """Return trajectories ranked by task similarity, dropping zero-overlap noise."""
    entries = store.load()
    scored = []
    for traj in entries:
        try:
            score = task_similarity(task, traj.task)
        except Exception:  # noqa: BLE001 - skip one bad entry, keep recalling
            continue
        if score > 0.0:
            scored.append((score, traj))
    # Highest score first; ties broken by newest created_at first.
    scored.sort(key=lambda item: (item[0], item[1].created_at), reverse=True)
    return [traj for _score, traj in scored[:limit]]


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
    return "\n\".join(blocks)


def get_recall_strategy(name: Optional[str] = None) -> Callable[..., List[Trajectory]]:
    """Return the configured recall strategy function.

    Unknown names fall back to ``similarity_n`` with a warning.
    """
    if name is None:
        name = settings.memory_recall_strategy
    if name == "recent":
        return recent_n
    if name == "similarity":
        return similarity_n
    logger.warning("Unknown recall strategy %r; falling back to similarity", name)
    return similarity_n
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/test_memory_recall.py -v`

Expected: 原有 5 个 + 新增 6 个全部通过。

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/memory/recall.py tests/test_memory_recall.py
git commit -m "feat(memory): 语义召回策略 similarity_n + 可插拔选择器"
```

---

### Task 3: 添加配置项 `memory_recall_strategy`

**Files:**
- Modify: `src/agent_controller/config.py`
- Modify: `.env.example`

- [ ] **Step 1: 修改 `config.py`**

在 `src/agent_controller/config.py` 的 `memory_recall_limit` 行之后追加：

```python
    memory_recall_strategy: Literal["recent", "similarity"] = "similarity"
```

最终 memory 配置区块形如：

```python
    # Action memory (record successful trajectories, recall on similar tasks)
    memory_enabled: bool = True
    memory_path: str = "memory/trajectories.json"
    memory_recall_limit: int = 5
    memory_recall_strategy: Literal["recent", "similarity"] = "similarity"
```

- [ ] **Step 2: 修改 `.env.example`**

在 `MEMORY_RECALL_LIMIT=5` 行之后追加：

```text
# 动作记忆召回策略：recent（最近 N 条）/ similarity（按任务相似度排序）
MEMORY_RECALL_STRATEGY=similarity
```

- [ ] **Step 3: 运行相关测试确认无回归**

Run: `pytest tests/test_memory_recall.py tests/test_memory_similarity.py tests/test_config.py -v`

Expected: 全部通过（`test_config.py` 如存在则确认配置解析无回归）。

- [ ] **Step 4: 提交**

```bash
git add src/agent_controller/config.py .env.example
git commit -m "feat(config): 动作记忆召回策略配置 memory_recall_strategy"
```

---

### Task 4: 修改 `RecallTool` 使用选择器

**Files:**
- Modify: `src/agent_controller/agent/tools.py`

- [ ] **Step 1: 修改导入**

把：

```python
from agent_controller.memory.recall import recent_n, render_markup
```

改为：

```python
from agent_controller.memory.recall import get_recall_strategy, render_markup
```

- [ ] **Step 2: 修改 `RecallTool.forward` 调用点**

把 `forward` 方法体中的：

```python
            trajs = recent_n(
                MemoryStore(settings.memory_path), task, settings.memory_recall_limit
            )
```

改为：

```python
            strategy = get_recall_strategy()
            trajs = strategy(
                MemoryStore(settings.memory_path), task, settings.memory_recall_limit
            )
```

- [ ] **Step 3: 写/更新 RecallTool 策略选择测试**

在 `tests/test_agent_tools.py`（若无则新建）追加：

```python
from unittest.mock import patch

from agent_controller.agent.tools import RecallTool


def test_recall_tool_uses_similarity_strategy_by_default(tmp_path):
    with patch("agent_controller.agent.tools.settings") as st:
        st.memory_enabled = True
        st.memory_path = str(tmp_path / "m.json")
        st.memory_recall_limit = 5
        st.memory_recall_strategy = "similarity"
        with patch(
            "agent_controller.agent.tools.get_recall_strategy"
        ) as mock_get_strategy:
            mock_strategy = MagicMock(return_value=[])
            mock_get_strategy.return_value = mock_strategy
            RecallTool().forward("打开计算器")
            mock_get_strategy.assert_called_once_with()
            mock_strategy.assert_called_once()


def test_recall_tool_uses_recent_strategy_when_configured(tmp_path):
    with patch("agent_controller.agent.tools.settings") as st:
        st.memory_enabled = True
        st.memory_path = str(tmp_path / "m.json")
        st.memory_recall_limit = 5
        st.memory_recall_strategy = "recent"
        with patch(
            "agent_controller.memory.recall.settings"
        ) as recall_settings:
            recall_settings.memory_recall_strategy = "recent"
            # Adding one trajectory makes recent_n return non-empty.
            from agent_controller.memory.store import MemoryStore
            from agent_controller.memory.models import Trajectory, TrajectoryStep
            store = MemoryStore(str(tmp_path / "m.json"))
            store.add(
                Trajectory(
                    task="打开计算器",
                    app="App",
                    steps=[TrajectoryStep(tool="click", target="btn_1")],
                    created_at="2026-06-21T10:00:00",
                )
            )
            result = RecallTool().forward("打开计算器")
            assert "打开计算器" in result
```

> 说明：这里不 patch `get_recall_strategy` 本身，而是 patch 其内部读取的 `recall.settings.memory_recall_strategy`，从而端到端验证 `RecallTool` → `get_recall_strategy` → `recent_n` 链路。

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/test_agent_tools.py -v`（或对应测试文件）

Expected: 通过。

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/agent/tools.py tests/test_agent_tools.py
git commit -m "feat(agent): RecallTool 通过 get_recall_strategy 选择召回策略"
```

---

### Task 5: 同步文档

**Files:**
- Modify: `docs/superpowers/specs/2026-06-21-action-memory-design.md`
- Modify: `README.md`
- Modify: `CLAUDE.md`

- [ ] **Step 1: 更新 v1 设计文档状态**

先 Read 文件 `docs/superpowers/specs/2026-06-21-action-memory-design.md`，找到顶部 frontmatter 的 `状态：` 行，改为：

```markdown
> **状态**：v1 已实现；v2 语义召回见 `2026-06-22-action-memory-v2-semantic-recall-design.md`
```

如正文中提到「后续可替换为 embedding/向量库」处，可追加一句：「v2 已引入 `similarity_n`（bigram-Jaccard）作为零依赖默认策略，选择器预留了 embedding 替换缝。」（可选，不影响功能）。

- [ ] **Step 2: 更新 `README.md`**

在配置表追加一行：

```markdown
| `MEMORY_RECALL_STRATEGY` | `similarity` | `recent`（最近 N 条）/ `similarity`（按任务相似度排序） |
```

在「路线图」追加/更新一项（放在 `动作记忆层 v1` 之后、cross-platform 之前）：

```markdown
- [x] 动作记忆层 v2（语义召回：按任务相似度排序历史路径）
```

- [ ] **Step 3: 更新 `CLAUDE.md`**

在 memory 层约定段落（关于 `MemoryStore` / `RecallTool` / `run_task` 附近）追加一句：

```markdown
- `memory_recall_strategy`（`recent`/`similarity`，默认 `similarity`）选择召回策略；`similarity` 使用字符 bigram + Jaccard 对中文任务描述排序，零依赖。
```

- [ ] **Step 4: 运行完整非集成测试确认无回归**

Run: `pytest -m "not integration" -q`

Expected: 全部通过。

- [ ] **Step 5: 提交**

```bash
git add docs/superpowers/specs/2026-06-21-action-memory-design.md README.md CLAUDE.md
git commit -m "docs: 同步语义召回 v2 配置与状态"
```

---

## 自我审查

### 1. Spec 覆盖检查

| Spec 章节 | 对应任务 |
|-----------|----------|
| §4.1 `task_similarity` 字符 bigram + Jaccard | Task 1 |
| §4.2 `similarity_n` 排序、过滤 0.0、同分 tie-break | Task 2 |
| §5 `get_recall_strategy` 选择器 + 未知回退 | Task 2 |
| §6 `memory_recall_strategy` 配置 | Task 3 |
| §7 错误处理（skip bad entry、未知策略回退、不抛异常） | Task 2/3 |
| `RecallTool` 调用点改一行 | Task 4 |
| 文档同步 | Task 5 |
| 测试策略 | Tasks 1/2/4 |

无缺口。

### 2. Placeholder 扫描

计划内无 TBD/TODO/"后续实现" 等占位符；所有代码块完整；测试用例具体。

### 3. 类型一致性检查

- 策略统一签名：`Callable[[MemoryStore, str, int], List[Trajectory]]`（实际用 `Callable[..., List[Trajectory]]`）。
- `get_recall_strategy` 默认读取 `settings.memory_recall_strategy`。
- `similarity_n` 返回 `List[Trajectory]`，与 `recent_n` 一致。
- `RecallTool.forward` 调用方式不变，仅把 `recent_n` 替换为 `strategy(...)`。

---

## 验收标准

- `pytest -m "not integration" -q` 全绿。
- `similarity_n` 按任务相似度降序返回轨迹，零重叠被过滤，同分按 `created_at` 新→旧。
- `get_recall_strategy("recent")` / `("similarity")` / 未知值 行为符合设计。
- `RecallTool` 根据 `settings.memory_recall_strategy` 调用对应策略。
- 文档（v1 spec、README、CLAUDE.md）已同步。
