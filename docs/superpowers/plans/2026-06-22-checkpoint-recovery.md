# Checkpoint 与状态恢复（错误恢复 Level 4）实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让 Agent 在桌面任务卡住时回到此前的「安全点」重新决策并重做该阶段，补齐错误恢复 Level 4（顾问式，不撤销副作用）。

**Architecture:** 新增横切模块 `src/agent_controller/recovery/`（models / stack），与 `memory/` 平级、互不依赖。会话内 `CheckpointStack` 经模块级 contextvar 暴露;`checkpoint`/`restore` 两个 tool 供 LLM 显式打点与回放;动作工具复用 verify 的 `classify_change` 做连续卡住检测，达阈值在返回串追加 restore 建议（顾问式）。会话边界复用 `run_task`，经重构同时承载 memory 与 recovery 两个关注点。全程 best-effort，`recovery_enabled=false` 整体旁路。

**Tech Stack:** Python 3.10+（dataclass、contextvars、datetime）、pydantic-settings、smolagents、pytest。无新增第三方依赖。

---

## 背景：现有真实签名（实现时遵守）

- `agent/tools.py` 顶部现有 import：`from agent_controller.agent.verify import classify_change, describe_change`、`from agent_controller.memory.models import TrajectoryStep`、`from agent_controller.memory.recorder import get_current_recorder`、`from agent_controller.memory.store import MemoryStore`、`from agent_controller.memory.recall import recent_n, render_markup`、`from agent_controller.perception import _capture_screen, get_screen_representation`。已有 `_capture_or_none()`、`_record_step(step)`、`_verify_clause(before)`。
- `ClickTool.forward(self, target) -> str`、`TypeTool.forward(self, target, text) -> str`：两者在 `settings.verify_actions` 开时算出 `outcome = classify_change(before, after)`（否则 `"unverified"`），随后 `_record_step(TrajectoryStep(...))` 再 `return msg`。
- `agent/verify.py`：`classify_change(before, after) -> str` 返回 `"changed"`/`"unchanged"`/`"unverified"`。
- `perception/__init__.py`：`perceive_screen() -> str`（当前屏 markup）、`_capture_screen()`（PIL Image，带 retry）。
- `memory/recorder.py`：contextvar 模式范例——`_current_recorder = ContextVar("current_recorder", default=None)`，配 `set_current_recorder` / `get_current_recorder` / `clear_current_recorder`。
- `memory/runner.py` 现状：`run_task(agent, task)`，`if not settings.memory_enabled: return agent.run(task)`，否则 set recorder → `agent.run` → finally clear → `if rec.steps:` 落盘（`datetime.now().isoformat(timespec="seconds")`）。
- `config.py`：`Settings(BaseSettings)`，字段 snake_case;现有 memory 三项后即 `log_level`。
- `cli.py`：`create_agent()` 的 `tools=[RecallTool(), ScreenshotTool(), ClickTool(), TypeTool(), PressTool(), LaunchAppTool()]`;`INSTRUCTIONS` 为 5 步工作流程;`main()` 调 `run_task(agent, args.task)`。`agent.tools` 是 `{name: tool}` dict。
- 测试约定：单测不触真实屏幕/模型;动作工具测试 patch `agent_controller.agent.tools.{_capture_screen,get_screen_representation,settings}`;`_fake_rep()` 返回 `resolve` 给出 `MarkedElement("btn_1", UIElement(type="button", bbox=(10,10,20,20), confidence=1.0))`（中心 `(20,20)`）。

---

## 文件结构

| 文件 | 职责 | 增/改 |
|------|------|------|
| `src/agent_controller/config.py` | 新增 `recovery_enabled`、`recovery_stuck_threshold` | 改 |
| `.env.example` | 配置示例 | 改 |
| `src/agent_controller/recovery/__init__.py` | 包入口 | 建 |
| `src/agent_controller/recovery/models.py` | `Checkpoint` 数据类 | 建 |
| `src/agent_controller/recovery/stack.py` | `CheckpointStack` + contextvar set/get/clear | 建 |
| `src/agent_controller/agent/tools.py` | `CheckpointTool`/`RestoreTool` + `_note_recovery` + click/type 接入 | 改 |
| `src/agent_controller/memory/runner.py` | `run_task` 重构，承载 memory + recovery | 改 |
| `src/agent_controller/cli.py` | 注册两个 tool + 提示语 | 改 |
| `README.md` / `CLAUDE.md` / 两份设计文档 | 文档 | 改 |

---

### Task 1: config 增 recovery 两项 + .env

**Files:**
- Modify: `src/agent_controller/config.py`
- Modify: `.env.example`
- Test: `tests/test_config.py`

- [ ] **Step 1: 追加失败测试**

在 `tests/test_config.py` 末尾追加：

```python
def test_recovery_defaults():
    s = Settings()
    assert s.recovery_enabled is True
    assert s.recovery_stuck_threshold == 2
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_config.py::test_recovery_defaults -v`
Expected: FAIL（`Settings` 无 `recovery_enabled` 属性）

- [ ] **Step 3: 修改 config.py**

在 `Settings` 的「Action memory」三项之后、「Logging」段之前插入：

```python
    # Error recovery Level 4 (checkpoint & restore)
    recovery_enabled: bool = True
    recovery_stuck_threshold: int = 2
```

- [ ] **Step 4: 修改 .env.example**

在 `MEMORY_RECALL_LIMIT=5` 之后追加：

```text

# 错误恢复 Level 4：卡住时回到安全点重新决策（true/false）
RECOVERY_ENABLED=true
# 连续多少次屏幕无变化判定为卡住、提示回到安全点
RECOVERY_STUCK_THRESHOLD=2
```

- [ ] **Step 5: 运行确认通过**

Run: `python -m pytest tests/test_config.py -v`
Expected: PASS（全部）

- [ ] **Step 6: 提交**

```bash
git add src/agent_controller/config.py .env.example tests/test_config.py
git commit -m "feat: config 增加错误恢复 Level 4 两项配置"
```

---

### Task 2: recovery 包 + Checkpoint 数据模型

**Files:**
- Create: `src/agent_controller/recovery/__init__.py`
- Create: `src/agent_controller/recovery/models.py`
- Test: `tests/test_recovery_models.py`

- [ ] **Step 1: 建包入口**

创建 `src/agent_controller/recovery/__init__.py`：

```python
"""Error recovery Level 4: checkpoint safe points and restore for re-decision."""
```

- [ ] **Step 2: 写失败测试**

创建 `tests/test_recovery_models.py`：

```python
from agent_controller.recovery.models import Checkpoint


def test_checkpoint_fields():
    cp = Checkpoint(
        label="已打开计算器",
        markup="[btn_1] button at (1,2,3,4)",
        step_index=3,
        created_at="2026-06-22T10:00:00",
    )
    assert cp.label == "已打开计算器"
    assert cp.markup == "[btn_1] button at (1,2,3,4)"
    assert cp.step_index == 3
    assert cp.created_at == "2026-06-22T10:00:00"
```

- [ ] **Step 3: 运行确认失败**

Run: `python -m pytest tests/test_recovery_models.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 4: 实现 models.py**

创建 `src/agent_controller/recovery/models.py`：

```python
"""Data model for an in-session recovery checkpoint (safe point).

A Checkpoint captures the screen state at a stable stage of a task. It is
held only in memory for the duration of one task run — never persisted —
because a safe point only makes sense for re-doing a stage of the *current*
task; next task's screen has moved on.
"""
from dataclasses import dataclass


@dataclass
class Checkpoint:
    label: str          # name the LLM gave this safe point, e.g. "已打开计算器"
    markup: str         # screen element markup at checkpoint time (perceive_screen text)
    step_index: int     # actions seen so far when this checkpoint was taken
    created_at: str      # ISO 8601 timestamp
```

- [ ] **Step 5: 运行确认通过**

Run: `python -m pytest tests/test_recovery_models.py -v`
Expected: PASS

- [ ] **Step 6: 提交**

```bash
git add src/agent_controller/recovery/__init__.py src/agent_controller/recovery/models.py tests/test_recovery_models.py
git commit -m "feat: recovery 数据模型 Checkpoint"
```

---

### Task 3: CheckpointStack + contextvar

**Files:**
- Create: `src/agent_controller/recovery/stack.py`
- Test: `tests/test_recovery_stack.py`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_recovery_stack.py`：

```python
from agent_controller.recovery.models import Checkpoint
from agent_controller.recovery.stack import (
    CheckpointStack,
    get_current_stack,
    set_current_stack,
    clear_current_stack,
)


def _cp(label):
    return Checkpoint(label=label, markup="m", step_index=0, created_at="2026-06-22T10:00:00")


def test_push_peek():
    s = CheckpointStack()
    assert s.peek() is None
    s.push(_cp("a"))
    s.push(_cp("b"))
    assert s.peek().label == "b"


def test_find_by_label_returns_nearest_match():
    s = CheckpointStack()
    s.push(_cp("a"))
    s.push(_cp("b"))
    s.push(_cp("a"))
    # nearest "a" from top is the last pushed one (step_index still 0 but identity by recency)
    assert s.find("a").label == "a"
    assert s.find("missing") is None


def test_note_outcome_counts_actions():
    s = CheckpointStack()
    s.note_outcome("changed")
    s.note_outcome("unchanged")
    assert s.actions_seen == 2


def test_note_outcome_changed_resets_streak():
    s = CheckpointStack(stuck_threshold=2)
    s.note_outcome("unchanged")
    assert s.consecutive_unchanged == 1
    s.note_outcome("changed")
    assert s.consecutive_unchanged == 0


def test_note_outcome_unverified_neither_counts_nor_resets_streak():
    s = CheckpointStack(stuck_threshold=2)
    s.note_outcome("unchanged")
    s.note_outcome("unverified")
    assert s.consecutive_unchanged == 1  # unchanged streak untouched by unverified


def test_note_outcome_returns_suggestion_at_threshold():
    s = CheckpointStack(stuck_threshold=2)
    s.push(_cp("阶段A"))
    assert s.note_outcome("unchanged") is None       # 1st, below threshold
    suggestion = s.note_outcome("unchanged")          # 2nd, hits threshold
    assert suggestion is not None
    assert "阶段A" in suggestion
    assert "restore" in suggestion


def test_note_outcome_suggestion_without_checkpoint_uses_bare_restore():
    s = CheckpointStack(stuck_threshold=1)
    suggestion = s.note_outcome("unchanged")
    assert "restore()" in suggestion


def test_contextvar_set_get_clear():
    assert get_current_stack() is None
    s = CheckpointStack()
    set_current_stack(s)
    assert get_current_stack() is s
    clear_current_stack()
    assert get_current_stack() is None
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_recovery_stack.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 实现 stack.py**

创建 `src/agent_controller/recovery/stack.py`：

```python
"""Session-scoped checkpoint stack, exposed via a contextvar.

Holds the safe points pushed during one task run plus the counters used for
stuck-detection. Outside a recorded run the current stack is None and callers
no-op. The stuck threshold is passed in at construction so action tools never
need to read settings — keeps them decoupled and easy to test.
"""
from contextvars import ContextVar
from typing import List, Optional

from agent_controller.recovery.models import Checkpoint

_current_stack: ContextVar[Optional["CheckpointStack"]] = ContextVar(
    "current_stack", default=None
)


class CheckpointStack:
    def __init__(self, stuck_threshold: int = 2):
        self.entries: List[Checkpoint] = []
        self.actions_seen: int = 0
        self.consecutive_unchanged: int = 0
        self.stuck_threshold = stuck_threshold

    def push(self, cp: Checkpoint) -> None:
        self.entries.append(cp)

    def peek(self) -> Optional[Checkpoint]:
        return self.entries[-1] if self.entries else None

    def find(self, label: str) -> Optional[Checkpoint]:
        for cp in reversed(self.entries):  # nearest match from the top
            if cp.label == label:
                return cp
        return None

    def note_outcome(self, outcome: str) -> Optional[str]:
        """Update counters from a verify outcome; return a stuck-suggestion or None.

        - "changed": reset the unchanged streak.
        - "unchanged": extend the streak; at/over threshold, return a hint.
        - "unverified": neither count toward nor reset the streak.
        Every call increments actions_seen.
        """
        self.actions_seen += 1
        if outcome == "changed":
            self.consecutive_unchanged = 0
            return None
        if outcome == "unchanged":
            self.consecutive_unchanged += 1
            if self.consecutive_unchanged >= self.stuck_threshold:
                top = self.peek()
                hint = f"restore('{top.label}')" if top is not None else "restore()"
                return (
                    f"⚠️ 已连续 {self.consecutive_unchanged} 次屏幕无变化，"
                    f"可 {hint} 回到安全点重新决策"
                )
        return None  # unverified


def set_current_stack(stack: Optional[CheckpointStack]) -> None:
    _current_stack.set(stack)


def get_current_stack() -> Optional[CheckpointStack]:
    return _current_stack.get()


def clear_current_stack() -> None:
    _current_stack.set(None)
```

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_recovery_stack.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/recovery/stack.py tests/test_recovery_stack.py
git commit -m "feat: CheckpointStack 会话内栈 + 卡住检测 + contextvar"
```

---

### Task 4: CheckpointTool + RestoreTool

**Files:**
- Modify: `src/agent_controller/agent/tools.py`
- Test: `tests/test_agent_tools.py`

- [ ] **Step 1: 追加失败测试**

在 `tests/test_agent_tools.py` 末尾追加：

```python
from agent_controller.agent.tools import CheckpointTool, RestoreTool
from agent_controller.recovery.stack import (
    CheckpointStack, set_current_stack, get_current_stack, clear_current_stack,
)


def test_checkpoint_and_restore_tool_names():
    assert CheckpointTool().name == "checkpoint"
    assert RestoreTool().name == "restore"


def test_checkpoint_pushes_when_stack_active():
    set_current_stack(CheckpointStack())
    try:
        with patch("agent_controller.agent.tools.perceive_screen",
                   return_value="[btn_1] button"):
            out = CheckpointTool().forward("阶段A")
        stack = get_current_stack()
        assert len(stack.entries) == 1
        assert stack.entries[0].label == "阶段A"
        assert stack.entries[0].markup == "[btn_1] button"
        assert "阶段A" in out
    finally:
        clear_current_stack()


def test_checkpoint_no_stack_is_notice():
    out = CheckpointTool().forward("阶段A")  # no stack set
    assert "未启用" in out or "无活动会话" in out


def test_restore_empty_stack_returns_notice():
    set_current_stack(CheckpointStack())
    try:
        out = RestoreTool().forward("")
    finally:
        clear_current_stack()
    assert "暂无安全点" in out


def test_restore_returns_compare_text_for_latest():
    stack = CheckpointStack()
    set_current_stack(stack)
    try:
        with patch("agent_controller.agent.tools.perceive_screen",
                   return_value="OLD-MARKUP"):
            CheckpointTool().forward("阶段A")
        with patch("agent_controller.agent.tools.perceive_screen",
                   return_value="NEW-MARKUP"):
            out = RestoreTool().forward("")
    finally:
        clear_current_stack()
    assert "阶段A" in out
    assert "OLD-MARKUP" in out
    assert "NEW-MARKUP" in out


def test_restore_unknown_label_returns_notice():
    stack = CheckpointStack()
    set_current_stack(stack)
    try:
        with patch("agent_controller.agent.tools.perceive_screen",
                   return_value="m"):
            CheckpointTool().forward("阶段A")
            out = RestoreTool().forward("不存在")
    finally:
        clear_current_stack()
    assert "未找到安全点" in out
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_agent_tools.py -v`
Expected: FAIL（`CheckpointTool`/`RestoreTool` 不存在）

- [ ] **Step 3: 修改 tools.py — 顶部 import**

把 `from agent_controller.perception import _capture_screen, get_screen_representation` 改为：

```python
from agent_controller.perception import (
    _capture_screen,
    get_screen_representation,
    perceive_screen,
)
```

在 memory import 区之后新增 recovery import 与 datetime：

```python
from datetime import datetime

from agent_controller.recovery.models import Checkpoint
from agent_controller.recovery.stack import get_current_stack
```

- [ ] **Step 4: 修改 tools.py — 新增两个工具类**

在 `RecallTool` 类定义之后新增：

```python
class CheckpointTool(Tool):
    name = "checkpoint"
    description = "记录一个安全点：完成一个稳定阶段（如已打开目标应用/进入目标页面）后调用，卡住时可回到此处。"
    inputs = {
        "label": {
            "type": "string",
            "description": "安全点名称，如 '已打开计算器'",
        }
    }
    output_type = "string"

    def forward(self, label: str) -> str:
        stack = get_current_stack()
        if stack is None:
            return "（恢复功能未启用或无活动会话，无法记录安全点）"
        try:
            markup = perceive_screen()
        except Exception:  # noqa: BLE001 - checkpoint is best-effort
            return f"无法记录安全点 '{label}'：截图失败"
        stack.push(Checkpoint(
            label=label,
            markup=markup,
            step_index=stack.actions_seen,
            created_at=datetime.now().isoformat(timespec="seconds"),
        ))
        return f"已记录安全点 '{label}'（第 {len(stack.entries)} 个）"


class RestoreTool(Tool):
    name = "restore"
    description = "回到安全点：返回该安全点当时的屏幕与当前屏幕对照，供你重新决策、重做该阶段。不会自动点击或输入。"
    inputs = {
        "label": {
            "type": "string",
            "description": "要回到的安全点名称；留空则取最近一个",
            "nullable": True,
        }
    }
    output_type = "string"

    def forward(self, label: str = "") -> str:
        stack = get_current_stack()
        if stack is None or not stack.entries:
            return "（暂无安全点可恢复）"
        cp = stack.peek() if not label else stack.find(label)
        if cp is None:
            return f"（未找到安全点 '{label}'）"
        try:
            current = perceive_screen()
        except Exception:  # noqa: BLE001 - restore is best-effort
            current = "（当前截图失败）"
        return (
            f"# 安全点 '{cp.label}'（打点时屏幕）\n{cp.markup}\n\n"
            f"# 当前屏幕\n{current}\n\n"
            "请对比两者，重新决策如何完成该阶段并继续操作。"
        )
```

- [ ] **Step 5: 运行确认通过**

Run: `python -m pytest tests/test_agent_tools.py -v`
Expected: PASS（原有 + 新 6 个）

- [ ] **Step 6: 提交**

```bash
git add src/agent_controller/agent/tools.py tests/test_agent_tools.py
git commit -m "feat: CheckpointTool/RestoreTool 安全点打点与回放"
```

---

### Task 5: 动作工具自动卡住检测

**Files:**
- Modify: `src/agent_controller/agent/tools.py`
- Test: `tests/test_agent_tools.py`

- [ ] **Step 1: 追加失败测试**

在 `tests/test_agent_tools.py` 末尾追加（`CheckpointStack` 等已在 Task 4 导入）：

```python
def test_click_appends_stuck_suggestion_at_threshold():
    stack = CheckpointStack(stuck_threshold=1)  # first unchanged trips it
    stack.push(Checkpoint(label="阶段A", markup="m", step_index=0,
                          created_at="2026-06-22T10:00:00"))
    set_current_stack(stack)
    tool = ClickTool()
    try:
        with patch.object(tool, "executor"), \
             patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
             patch("agent_controller.agent.tools._capture_screen",
                   side_effect=[Image.new("RGB", (40, 40), "white"),
                                Image.new("RGB", (40, 40), "white")]), \
             patch("agent_controller.agent.tools.settings") as st:
            st.verify_actions = True   # unchanged (white==white) -> outcome "unchanged"
            result = tool.forward("btn_1")
    finally:
        clear_current_stack()
    assert "restore('阶段A')" in result


def test_click_no_suggestion_without_stack():
    tool = ClickTool()
    with patch.object(tool, "executor"), \
         patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
         patch("agent_controller.agent.tools._capture_screen",
               side_effect=[Image.new("RGB", (40, 40), "white"),
                            Image.new("RGB", (40, 40), "white")]), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = True
        result = tool.forward("btn_1")  # no stack -> _note_recovery no-ops
    assert "restore" not in result
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_agent_tools.py::test_click_appends_stuck_suggestion_at_threshold -v`
Expected: FAIL（`_note_recovery` 不存在 / msg 无 restore 子句）

- [ ] **Step 3: 修改 tools.py — 新增 `_note_recovery` helper**

在 `_record_step` 定义之后新增：

```python
def _note_recovery(outcome: str) -> str:
    """Feed an action outcome to the current checkpoint stack for stuck-detection.

    Best-effort: no stack (recovery off / outside run_task / tests) is a no-op
    returning "", and a stack error must never break the action that just ran.
    Returns a "; <suggestion>" clause to append, or "" when nothing to add.
    """
    stack = get_current_stack()
    if stack is None:
        return ""
    try:
        suggestion = stack.note_outcome(outcome)
    except Exception:  # noqa: BLE001 - detection must never fail the action
        return ""
    return ("; " + suggestion) if suggestion else ""
```

- [ ] **Step 4: 修改 tools.py — ClickTool.forward 接入**

把 `ClickTool.forward` 的结尾两行：

```python
        _record_step(TrajectoryStep(tool="click", target=target, coords=(cx, cy), outcome=outcome))
        return msg
```

改为：

```python
        _record_step(TrajectoryStep(tool="click", target=target, coords=(cx, cy), outcome=outcome))
        msg += _note_recovery(outcome)
        return msg
```

- [ ] **Step 5: 修改 tools.py — TypeTool.forward 接入**

把 `TypeTool.forward` 的结尾两行：

```python
        _record_step(TrajectoryStep(tool="type", target=target, text=text, coords=(cx, cy), outcome=outcome))
        return msg
```

改为：

```python
        _record_step(TrajectoryStep(tool="type", target=target, text=text, coords=(cx, cy), outcome=outcome))
        msg += _note_recovery(outcome)
        return msg
```

- [ ] **Step 6: 运行确认通过**

Run: `python -m pytest tests/test_agent_tools.py -v`
Expected: PASS（含原有验证/记录测试 + Task 4/5 新增）

- [ ] **Step 7: 提交**

```bash
git add src/agent_controller/agent/tools.py tests/test_agent_tools.py
git commit -m "feat: 动作工具复用 verify 做连续卡住检测并顾问式建议 restore"
```

---

### Task 6: run_task 重构（同时承载 memory 与 recovery）

**Files:**
- Modify: `src/agent_controller/memory/runner.py`
- Test: `tests/test_memory_runner.py`

- [ ] **Step 1: 更新现有测试 helper 并追加失败测试**

把 `tests/test_memory_runner.py` 顶部的 `_patch_settings` 替换为（新增 `recovery` 参数，显式设置两项，避免 MagicMock 真值导致 recovery 被意外开启）：

```python
def _patch_settings(tmp_path, enabled=True, recovery=False):
    st = patch("agent_controller.memory.runner.settings").start()
    st.memory_enabled = enabled
    st.memory_path = str(tmp_path / "m.json")
    st.recovery_enabled = recovery
    st.recovery_stuck_threshold = 2
    return st
```

在文件末尾追加：

```python
def test_recovery_only_enters_wrapper_and_sets_stack(tmp_path):
    # memory off, recovery on: must still wrap the run and expose a stack.
    _patch_settings(tmp_path, enabled=False, recovery=True)
    seen = {}
    try:
        class _A:
            def run(self, task):
                from agent_controller.recovery.stack import get_current_stack
                seen["stack"] = get_current_stack()
                return "ok"
        out = run_task(_A(), "t")
        assert out == "ok"
        assert seen["stack"] is not None
    finally:
        patch.stopall()


def test_stack_cleared_after_run(tmp_path):
    _patch_settings(tmp_path, enabled=False, recovery=True)
    try:
        class _A:
            def run(self, task):
                return "ok"
        run_task(_A(), "t")
        from agent_controller.recovery.stack import get_current_stack
        assert get_current_stack() is None
    finally:
        patch.stopall()


def test_both_disabled_bypasses(tmp_path):
    _patch_settings(tmp_path, enabled=False, recovery=False)
    try:
        agent = _Agent(result="done")
        out = run_task(agent, "do it")
        assert out == "done"
        assert agent.calls == 1
        from agent_controller.recovery.stack import get_current_stack
        assert get_current_stack() is None
    finally:
        patch.stopall()
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_memory_runner.py -v`
Expected: FAIL（`run_task` 尚未读 `recovery_enabled` / 未建栈）

- [ ] **Step 3: 重构 runner.py**

把 `src/agent_controller/memory/runner.py` 整体替换为：

```python
"""Run a task with action-memory recording and recovery checkpointing.

Wraps ``agent.run(task)`` as the single task-session boundary. Two independent
cross-cutting concerns hang off it, each gated by its own setting:
- memory: a session recorder collects steps; on SUCCESS a non-empty trajectory
  is persisted (failures and empty paths are not).
- recovery: a session CheckpointStack is exposed for the checkpoint/restore
  tools and stuck-detection.
Both are best-effort — a store failure never masks a completed task. If both
are disabled the wrapper is bypassed entirely.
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
from agent_controller.recovery.stack import (
    CheckpointStack,
    set_current_stack,
    clear_current_stack,
)
from agent_controller.perception.window import get_active_window

logger = logging.getLogger(__name__)


def run_task(agent, task: str):
    """Run ``task`` on ``agent`` with memory recording and recovery checkpointing."""
    mem_on = settings.memory_enabled
    rec_on = settings.recovery_enabled
    if not mem_on and not rec_on:
        return agent.run(task)

    recorder = None
    if mem_on:
        try:
            app = get_active_window().title
        except Exception:  # noqa: BLE001 - context is optional
            app = ""
        recorder = TrajectoryRecorder(task=task, app=app)
        set_current_recorder(recorder)
    if rec_on:
        set_current_stack(CheckpointStack(stuck_threshold=settings.recovery_stuck_threshold))

    try:
        result = agent.run(task)
    finally:
        if mem_on:
            clear_current_recorder()
        if rec_on:
            clear_current_stack()

    # Persist only a non-empty successful trajectory. An empty path is not a
    # useful recall example and would overwrite a prior good one (same task).
    if recorder is not None and recorder.steps:
        try:
            traj = recorder.to_trajectory(
                created_at=datetime.now().isoformat(timespec="seconds")
            )
            MemoryStore(settings.memory_path).add(traj)
        except Exception:  # noqa: BLE001 - recording must never break the task
            logger.warning("Failed to persist trajectory for task %r", task, exc_info=True)

    return result
```

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_memory_runner.py -v`
Expected: PASS（原有 5 个 + 新 3 个）

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/memory/runner.py tests/test_memory_runner.py
git commit -m "feat: run_task 重构，同时承载 memory 与 recovery 会话边界"
```

---

### Task 7: cli 接线（注册两个 tool + 提示语）

**Files:**
- Modify: `src/agent_controller/cli.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: 追加失败测试**

在 `tests/test_cli.py` 末尾追加：

```python
def test_create_agent_has_recovery_tools():
    agent = create_agent()
    names = set(agent.tools.keys())
    assert "checkpoint" in names
    assert "restore" in names
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_cli.py::test_create_agent_has_recovery_tools -v`
Expected: FAIL（无 checkpoint/restore 工具）

- [ ] **Step 3: 修改 cli.py — import**

把工具 import 段改为（按字母序插入两个新工具）：

```python
from agent_controller.agent.tools import (
    CheckpointTool,
    ClickTool,
    LaunchAppTool,
    PressTool,
    RecallTool,
    RestoreTool,
    ScreenshotTool,
    TypeTool,
)
```

- [ ] **Step 4: 修改 cli.py — INSTRUCTIONS**

把 `INSTRUCTIONS` 整体替换为：

```python
INSTRUCTIONS = """你是一名桌面操控助手。你可以通过截图观察屏幕，并通过鼠标、键盘操作电脑。

工作流程：
1. 开始任务前，先调用 recall(task) 查看是否有相似历史任务的成功路径，有则参考、无则正常进行。
2. 操作前先调用 screenshot() 观察当前屏幕，它会返回带 ID 的元素列表。
3. 点击或输入时，优先使用元素 ID（如 btn_1）；找不到时可用文本标签或 "x,y" 坐标。
4. 每次操作后再次截图确认结果，必要时重试。
5. 完成一个稳定阶段（如已打开目标应用、已进入目标页面）后，调用 checkpoint('阶段名') 记录安全点。
6. 若收到「连续无变化」提示或发现卡住，调用 restore() 取回最近安全点与当前屏幕对照，重新决策后重做该阶段。
7. 完成任务后用 final_answer() 返回结果。
"""
```

- [ ] **Step 5: 修改 cli.py — tools 列表**

把 `create_agent` 的 `tools` 列表替换为：

```python
    tools = [
        RecallTool(),
        ScreenshotTool(),
        ClickTool(),
        TypeTool(),
        PressTool(),
        LaunchAppTool(),
        CheckpointTool(),
        RestoreTool(),
    ]
```

- [ ] **Step 6: 运行确认通过 + 全量回归**

Run: `python -m pytest tests/test_cli.py -v`
Expected: PASS

Run: `python -m pytest -m "not integration" -q`
Expected: PASS（全部单测）

- [ ] **Step 7: 提交**

```bash
git add src/agent_controller/cli.py tests/test_cli.py
git commit -m "feat: cli 注册 checkpoint/restore 工具并补充提示语引导"
```

---

### Task 8: 文档更新

**Files:**
- Modify: `docs/superpowers/specs/2026-06-18-desktop-agent-design.md`
- Modify: `docs/superpowers/specs/2026-06-22-checkpoint-recovery-design.md`
- Modify: `README.md`
- Modify: `CLAUDE.md`

- [ ] **Step 1: 设计文档 §6.2 Level 4 勾选**

在 `2026-06-18-desktop-agent-design.md` 把：

```markdown
| Level 4 | 回退到上一个 checkpoint | ⏳ 第二阶段 |
```

替换为：

```markdown
| Level 4 | 回到最近安全点重新决策并重做该阶段（顾问式，不撤销副作用） | ✅ |
```

- [ ] **Step 2: 设计文档 §8.2 勾选**

把：

```markdown
- [ ] checkpoint 与状态恢复
```

替换为：

```markdown
- [x] checkpoint 与状态恢复 v1（2026-06-22）：安全点+重做阶段语义，checkpoint/restore 工具 + 连续卡住自动建议；仅会话内存，由 RECOVERY_ENABLED 控制。
```

- [ ] **Step 3: 2026-06-22 spec 顶部状态行更新**

把 `2026-06-22-checkpoint-recovery-design.md` 顶部：

```markdown
> 状态：已通过头脑风暴确认，待转写实现计划。
```

替换为：

```markdown
> 状态：已实现（2026-06-22）。
```

- [ ] **Step 4: README 路线图勾选**

在 `README.md` 把：

```markdown
- [ ] checkpoint 与状态恢复（错误恢复 Level 4）
```

替换为：

```markdown
- [x] checkpoint 与状态恢复 v1（错误恢复 Level 4：安全点+重做阶段，顾问式）
```

- [ ] **Step 5: README 配置表追加两行**

在配置项表格 `MEMORY_RECALL_LIMIT` 行之后追加：

```markdown
| `RECOVERY_ENABLED` | `true` | 卡住时回到安全点重新决策（错误恢复 Level 4） |
| `RECOVERY_STUCK_THRESHOLD` | `2` | 连续多少次屏幕无变化判定为卡住并提示 restore |
```

- [ ] **Step 6: CLAUDE.md 补一条约定**

在 CLAUDE.md「Conventions that matter across files」区，记忆约定那条之后追加：

```markdown
- **错误恢复 Level 4（checkpoint，会话内、顾问式）.** `recovery/` 与 `memory/` 平级、互不依赖：`CheckpointStack`（`recovery/stack.py`）经 contextvar 暴露，仅活在单次任务运行的内存里（不落盘）。`checkpoint(label)` 工具截当前屏 markup 压栈;`restore(label?)` 返回安全点 markup + 当前 markup 的对照供 LLM 重做该阶段（不自动点击）。动作工具复用 `classify_change` 的 outcome 经 `_note_recovery`/`CheckpointStack.note_outcome` 做连续 `unchanged` 计数，达 `recovery_stuck_threshold` 时在返回串追加 restore 建议（顾问式，沿用 Level 3「只报告不自动重试」）。会话边界由 `run_task`（`memory/runner.py`）统一承载 memory 与 recovery，各自独立开关;`RECOVERY_ENABLED=false` 整体旁路，任何失败不拖垮主任务。`unverified` 不计入卡住。`CheckpointStack` 的阈值在构造时注入，动作工具不直接读 settings。`Checkpoint.step_index` 记录打点时已见动作数。`restore` 指定 label 未命中直接报「未找到」、不静默回退。`memory` 与 `recovery` 互不 import。
```

- [ ] **Step 7: 提交**

```bash
git add README.md CLAUDE.md docs/superpowers/specs/2026-06-18-desktop-agent-design.md docs/superpowers/specs/2026-06-22-checkpoint-recovery-design.md
git commit -m "docs: 记录错误恢复 Level 4（checkpoint 与状态恢复）"
```

---

## 自我审查

### Spec 覆盖检查

| 设计文档要求 | 对应 Task |
|--------------|-----------|
| §2 安全点+重做阶段语义 | Task 4/5（restore 回放 + 卡住检测）整体体现 |
| §3 自动检测而非强制回退 | Task 5（`_note_recovery` 追加建议，不强制） |
| §4 仅会话内存 | Task 3（`CheckpointStack` 无持久化）/Task 6（finally clear） |
| §5 模块结构 recovery/ | Task 2/3 |
| §6 Checkpoint 数据模型（只存 markup） | Task 2，写入于 Task 4 |
| §7 CheckpointStack（计数/阈值/contextvar） | Task 3 |
| §8 两个 tool 契约（restore 不动手、未命中报错、栈空提示） | Task 4 |
| §9 自动卡住检测（unverified 不计、阈值默认2） | Task 3（note_outcome）/Task 5（接入） |
| §10.1 run_task 重构 | Task 6 |
| §10.2 动作工具接入 | Task 5 |
| §10.3 cli 接线 + 提示语 | Task 7 |
| §10.4 配置两项 | Task 1 |
| §11 best-effort 隔离 | Task 3/4/5/6（吞错 + 栈 None no-op） |
| §12 可扩展缝 | Task 3（note_outcome 信号可换）/Task 2（字段可增） |
| §13 与 memory 独立、与 Level 3 衔接 | Task 6（独立开关/contextvar）/Task 5（复用 classify_change） |
| §14 测试策略 | 各 Task 的 TDD 步骤 |
| §15 验收（文档勾选） | Task 8 |

### Placeholder 扫描
无 TBD/TODO;每个改代码步骤均给出完整代码与确切命令。

### 类型一致性
- `Checkpoint(label, markup, step_index, created_at)`：Task 2 定义，Task 4 构造，Task 5 测试构造一致。
- `CheckpointStack(stuck_threshold=2)` / `push` / `peek` / `find` / `note_outcome(outcome)->Optional[str]` / `actions_seen` / `consecutive_unchanged`：Task 3 定义，Task 4/5/6 一致使用。
- `set_current_stack` / `get_current_stack` / `clear_current_stack`：Task 3 定义，Task 4/5/6 一致调用。
- `_note_recovery(outcome)->str`（返回 `"; ..."` 或 `""`）：Task 5 定义并接入 click/type。
- `perceive_screen()`：现有函数，Task 3 起在 tools.py 顶部 import，Task 4 工具调用、测试 patch `agent_controller.agent.tools.perceive_screen`。
- `run_task(agent, task)`：Task 6 重构签名不变，cli（Task 7）调用不变。
- 工具名 `checkpoint` / `restore`：Task 4 定义，Task 7 注册并断言。

### 风险备注
- **现有 runner 测试兼容**：Task 6 Step 1 显式更新 `_patch_settings` 设 `recovery_enabled=False`（默认），使原 5 个 memory 测试在重构后行为不变（recovery 旁路），不依赖 MagicMock 真值。
- **现有动作测试兼容**：`_note_recovery` 无栈时返回 `""`，原动作工具测试未设栈，msg 不变;`CheckpointStack` 阈值经构造注入，动作工具不读 `settings.recovery_*`，故 patch 的 settings MagicMock 不影响检测。
- **循环依赖**：`recovery/` 只依赖自身（models←stack）;`tools.py` 顶部 import `recovery.models`/`recovery.stack`（无反向依赖 agent）;`memory/runner.py` 新增 import `recovery.stack`（recovery 不 import memory），无环。
- **smolagents 可选参数**：`RestoreTool` 的 `label` 用 `"nullable": True` 表达可选，`forward(self, label="")`。若运行期 smolagents 版本不接受 nullable，则去掉 nullable、保留必填并在 description 注明「留空传空字符串」。
