# 操作后截图对比接入工具层实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把已实现的 `compare.images_differ` 接入 Agent 工具层，让 `click` / `type` 动作执行后自动截图对比，把「屏幕已变化 / 无明显变化」反馈拼进返回给 LLM 的字符串，落地错误恢复 Level 3（让 LLM 基于最新状态自行决定是否重试）。**只报告、不自动重试。**

**Architecture:** 在 `ClickTool` / `TypeTool` 的 `forward` 中，动作前后各截一次屏，用 `images_differ` 判断是否生效，把结论附加到返回字符串。是否启用由新增 config 项 `verify_actions`（默认 `true`）控制，可经 `.env` 关闭。截图复用 `perception/__init__.py` 已有的 `_capture_screen()`（带重试），保持单一捕获入口。

**Tech Stack:** Python 3.10+, Pillow, pydantic-settings, pytest（沿用既有栈，无新依赖）。

---

## 背景：现有真实签名（实现时遵守）

- `images_differ(before, after, threshold=0.02) -> bool` —— `src/agent_controller/perception/compare.py`，返回 `bool`（已用 `bool(...)` 包裹）。
- `ClickTool.forward(self, target) -> str` / `TypeTool.forward(self, target, text) -> str` —— `src/agent_controller/agent/tools.py`，当前返回形如 `f"Clicked target '{target}' at ({cx}, {cy})"`。两者 `__init__` 都 `self.executor = _EXECUTOR`（模块级共享单例）。
- `_capture_screen()` —— `src/agent_controller/perception/__init__.py`，`@with_retry` 包裹，返回 `PIL.Image`。是带重试的截图入口。
- `Settings`（`src/agent_controller/config.py`）用 `pydantic_settings`，字段 snake_case、env 大写；现有布尔字段范例：`omniparser_enable_caption: bool = False`。
- `get_screen_representation()` 内部已 `from agent_controller.action.retry import with_retry` 并定义 `_capture_screen`；tools 已大量使用「函数内 import」规避循环依赖（如 `from agent_controller.perception import perceive_screen`）。
- 测试约定：tools 测试在 `tests/test_agent_tools.py`，仅断言不触发真实屏幕/模型；compare 测试在 `tests/test_compare.py`。

---

## 设计要点（拍板结果）

1. **只报告不自动重试**：动作后对比，把结论文本追加到返回值，由 LLM 决策。避免对「本就不改变屏幕的合法动作」误重试。
2. **config 开关 `verify_actions`，默认 `true`**：与 `detector_backend` 等风格一致，可 `.env` 关闭。
3. **截图失败不可拖垮动作**：验证是 best-effort。截图或对比抛错时，吞掉异常并在返回串注明「无法验证」，绝不让验证失败掩盖「动作已执行」这一事实。
4. **复用 `_capture_screen`**：统一走带重试的捕获入口，不在 tools 里新建 `ScreenshotCapture()`。

返回字符串约定（追加在原文案之后，分号分隔）：
- 生效：`"Clicked target 'btn_1' at (120, 30); screen changed (action took effect)"`
- 无变化：`"...; screen unchanged (action may not have taken effect)"`
- 验证关闭：保持原文案，不追加。
- 验证出错：`"...; could not verify (screenshot failed)"`

---

### Task 1: config 增加 verify_actions 开关

**Files:**
- Modify: `src/agent_controller/config.py`
- Modify: `.env.example`
- Modify: `tests/test_config.py`

- [ ] **Step 1: 追加失败测试**

```python
# tests/test_config.py (append)
def test_verify_actions_default_true():
    s = Settings()
    assert s.verify_actions is True
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_config.py::test_verify_actions_default_true -v`
Expected: FAIL（字段不存在）

- [ ] **Step 3: 修改 config.py**

在 `Settings` 的 OmniParser 段之后、Logging 段之前插入：

```python
    # Action verification (post-action screenshot diff)
    verify_actions: bool = True
```

- [ ] **Step 4: 修改 .env.example**

在 `OMNIPARSER_DEVICE=auto` 之后追加：

```text

# 动作执行后截图对比，向 LLM 报告是否生效（true/false）
VERIFY_ACTIONS=true
```

- [ ] **Step 5: 运行确认通过**

Run: `pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 6: 提交**

```bash
git add src/agent_controller/config.py .env.example tests/test_config.py
git commit -m "feat: config 增加 verify_actions 开关"
```

---

### Task 2: 动作验证辅助函数（纯逻辑，可独立测试）

**Files:**
- Create: `src/agent_controller/agent/verify.py`
- Create: `tests/test_verify.py`

将「截图前后对比并生成反馈文案」抽成一个不依赖真实屏幕的纯函数，便于单测（注入 before/after 图与 differ）。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_verify.py
from PIL import Image
from agent_controller.agent.verify import describe_change


def _img(color):
    return Image.new("RGB", (40, 40), color=color)


def test_describe_change_detects_difference():
    msg = describe_change(_img("white"), _img("black"))
    assert "changed" in msg
    assert "took effect" in msg


def test_describe_change_detects_no_difference():
    msg = describe_change(_img("white"), _img("white"))
    assert "unchanged" in msg


def test_describe_change_handles_none_after():
    # 截图失败时 after 为 None → 返回“无法验证”，不抛错
    msg = describe_change(_img("white"), None)
    assert "could not verify" in msg
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_verify.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 实现 verify.py**

```python
# src/agent_controller/agent/verify.py
"""Post-action verification helpers.

Compares a before/after screenshot pair and produces a short human-readable
clause that gets appended to a tool's return string, so the LLM can judge
whether an action took effect (error-recovery Level 3).
"""
from typing import Optional

from PIL import Image

from agent_controller.perception.compare import images_differ


def describe_change(
    before: Optional[Image.Image], after: Optional[Image.Image]
) -> str:
    """Return a clause describing whether the screen changed.

    Either image being None (e.g. a screenshot failure) yields a
    "could not verify" clause rather than raising — verification is
    best-effort and must never mask the fact that the action ran.
    """
    if before is None or after is None:
        return "could not verify (screenshot failed)"
    try:
        if images_differ(before, after):
            return "screen changed (action took effect)"
        return "screen unchanged (action may not have taken effect)"
    except Exception:  # noqa: BLE001 - verification is best-effort
        return "could not verify (comparison failed)"
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_verify.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/agent/verify.py tests/test_verify.py
git commit -m "feat: 动作验证辅助 describe_change（纯逻辑）"
```

---

### Task 3: ClickTool / TypeTool 接入验证

**Files:**
- Modify: `src/agent_controller/agent/tools.py`
- Modify: `tests/test_agent_tools.py`

- [ ] **Step 1: 追加失败测试（mock 掉 executor、截图、表示层，验证返回串）**

```python
# tests/test_agent_tools.py (append)
from unittest.mock import patch, MagicMock
from PIL import Image
from agent_controller.perception.detector import UIElement
from agent_controller.representation.registry import MarkedElement


def _fake_rep():
    rep = MagicMock()
    rep.resolve.return_value = MarkedElement(
        "btn_1", UIElement(type="button", bbox=(10, 10, 20, 20), confidence=1.0)
    )
    return rep


def test_click_appends_change_report_when_verify_on():
    tool = ClickTool()
    with patch.object(tool, "executor") as ex, \
         patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
         patch("agent_controller.agent.tools._capture_screen",
               side_effect=[Image.new("RGB", (40, 40), "white"),
                            Image.new("RGB", (40, 40), "black")]), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = True
        result = tool.forward("btn_1")
    assert "screen changed" in result
    ex.click.assert_called_once()


def test_click_no_report_when_verify_off():
    tool = ClickTool()
    with patch.object(tool, "executor"), \
         patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = False
        result = tool.forward("btn_1")
    assert "screen" not in result  # 无验证子句
    assert "Clicked" in result
```

注意：`get_screen_representation` 与 `_capture_screen` 当前在 `agent_controller.perception` 中；tools 通过函数内 import 使用。为可 patch，Task 3 Step 2 会把这两个名字在 `tools.py` 模块顶部 import（保持函数内调用改为模块级引用），patch 路径用 `agent_controller.agent.tools.<name>`。

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_agent_tools.py -v`
Expected: FAIL（当前返回串无验证子句；patch 目标名不存在于 tools 模块）

- [ ] **Step 3: 修改 tools.py**

在文件顶部新增 import（模块级，便于测试 patch 且避免每次调用重复 import）：

```python
from agent_controller.config import settings
from agent_controller.perception import _capture_screen, get_screen_representation
from agent_controller.agent.verify import describe_change
```

> 循环依赖核查：`agent_controller.perception` 顶部不 import `agent_controller.agent`，`agent_controller.config` 亦然，故模块级 import 安全（agent 依赖 perception/config，反向无依赖）。

新增一个共享内部方法（放在模块级函数或基类均可；这里用模块级函数，保持 tools 简单）：

```python
def _verify_clause(before) -> str:
    """Capture an 'after' screenshot and describe the change vs `before`.

    Best-effort: returns '' when before is None (pre-capture failed).
    """
    if before is None:
        return "; could not verify (screenshot failed)"
    try:
        after = _capture_screen()
    except Exception:  # noqa: BLE001
        after = None
    return "; " + describe_change(before, after)


def _capture_or_none():
    try:
        return _capture_screen()
    except Exception:  # noqa: BLE001
        return None
```

把 `ClickTool.forward` 改为：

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
        if settings.verify_actions:
            msg += _verify_clause(before)
        return msg
```

把 `TypeTool.forward` 改为（同样模式，动作为 click+type）：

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
        if settings.verify_actions:
            msg += _verify_clause(before)
        return msg
```

> 说明：`get_screen_representation()` 已在动作前调用一次（用于解析 target），但它内部还做 OCR/检测，开销大；验证用的 before 截图改用轻量 `_capture_screen()` 单独取，避免重复跑检测。`PressTool` / `LaunchAppTool` 暂不接入（按键/启动应用的「生效」语义不明确，留待后续按需扩展）。

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_agent_tools.py -v`
Expected: PASS

- [ ] **Step 5: 全量回归**

Run: `pytest -m "not integration" -q`
Expected: PASS（全部单测通过，集成测试不收集）

- [ ] **Step 6: 提交**

```bash
git add src/agent_controller/agent/tools.py tests/test_agent_tools.py
git commit -m "feat: click/type 动作后截图对比并向 LLM 报告是否生效"
```

---

### Task 4: 文档更新

**Files:**
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-06-18-desktop-agent-design.md`
- Modify: `CLAUDE.md`

- [ ] **Step 1: README 配置表追加一行**

在配置项表格追加：

```markdown
| `VERIFY_ACTIONS` | `true` | 动作后截图对比，向 LLM 报告是否生效 |
```

- [ ] **Step 2: 设计文档 §8.3 勾选完成**

把：

```markdown
- [ ] **操作前后截图对比接入工具层**：比较工具已就绪，但 tools 尚未在动作后调用它做自我纠正（错误恢复 Level 3）。
```

替换为：

```markdown
- [x] **操作前后截图对比接入工具层**（2026-06-20）：`ClickTool`/`TypeTool` 动作后截图对比，把「屏幕已变化/无变化」反馈给 LLM（错误恢复 Level 3，只报告不自动重试，由 `VERIFY_ACTIONS` 控制）。
```

- [ ] **Step 3: CLAUDE.md 补充约定**

在「Cross-file conventions」补一条：

```markdown
- **动作生效验证**：`ClickTool`/`TypeTool` 在 `verify_actions` 开启时，动作后用 `compare.images_differ` 对比前后截图，把结论追加到返回字符串供 LLM 判断。验证是 best-effort，截图/对比失败不影响动作本身。
```

- [ ] **Step 4: 提交**

```bash
git add README.md docs/superpowers/specs/2026-06-18-desktop-agent-design.md CLAUDE.md
git commit -m "docs: 记录动作后验证（VERIFY_ACTIONS）"
```

---

## 自我审查

### 覆盖检查

| 目标 | 对应 Task |
|------|-----------|
| config 开关 verify_actions | Task 1 |
| 对比+文案纯逻辑（可单测） | Task 2 |
| click/type 接入、向 LLM 报告 | Task 3 |
| 只报告不自动重试 | Task 3（无重试逻辑） |
| best-effort（验证失败不掩盖动作执行） | Task 2/3（None 处理 + try 吞错） |
| 文档同步 | Task 4 |

### 类型一致性

- `images_differ(before, after, threshold=0.02) -> bool`：Task 2 调用一致。
- `describe_change(before: Optional[Image], after: Optional[Image]) -> str`：Task 2 定义，Task 3 经 `_verify_clause` 调用。
- `_capture_screen() -> Image`：复用 perception 既有入口，Task 3 模块级 import 后 patch。
- tool 返回类型仍为 `str`，向后兼容（仅在串尾追加子句）。

### 风险备注

- **循环依赖**：`tools.py` 模块级 import `perception._capture_screen`、`config.settings`、`agent.verify`。已核查 perception/config 不反向依赖 agent，安全。`verify.py` 仅依赖 `perception.compare`（numpy/PIL），无环。
- **性能**：验证为每次 click/type 额外一次 `_capture_screen`（mss grab，约数十毫秒），不跑检测/OCR，开销可接受；可经 `VERIFY_ACTIONS=false` 关闭。
- **`_capture_screen` 是「私有」名**：以下划线开头，但已是 perception 内既定的带重试捕获入口；本计划复用而非新建，避免多个截图路径。若后续要公开，可改名 `capture_screen` 并更新引用（不在本计划范围）。
- **不接入 PressTool/LaunchAppTool**：按键与启动应用的「生效」判定语义模糊（可能无可见变化或需等待窗口），本计划聚焦 click/type 两个高频且语义清晰的动作。
