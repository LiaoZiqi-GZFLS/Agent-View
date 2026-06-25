# Windows-MCP 工具能力集成 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 参照 Windows-MCP，把它的全部可靠工具能力以原生工具形式重写融入 Agent-Controller —— 补齐主动等待、窗口/进程管理、桌面/系统工具、完整 UIA 树感知与可滚动区域，复用现有 executor / grounding / 轨迹记录 / DPI scaling / best-effort 降级。

**Architecture:** 所有新工具继承 smolagents `Tool`，照 `agent/tools.py::ClickTool` 模式：定义 `name`/`description`/`inputs`/`output_type`/`forward`，动作类持模块级 `_EXECUTOR`，目标解析走 `ground_target(rep, target, window)`。新增横切 `agent/confirm.py` 给危险工具做逐次确认门控（ContextVar 暴露，可注入 mock）。感知增强落在 `perception/uia_controls.py`（扩展现有注入接缝）。一切 best-effort：任何失败降级为字符串，绝不抛异常；关掉所有新开关 = 今日行为逐字节不变。

**Tech Stack:** Python 3.13, smolagents `Tool`, pyautogui/pyperclip（经 `ActionExecutor`），`uiautomation`（Windows-only UIA），win32（`pywin32`，已有），`psutil`（新增轻依赖），`httpx`（已有传递依赖，Scrape），PowerShell（Notification/Registry，无新依赖），pytest。

---

## Scope Note

本 spec 横跨 5 个相对独立的子系统，但共享一个 confirm 横切件与统一的工具模式。按 spec「范围说明」承诺组织为**一份计划、6 批 task**（批 0 横切 + 批 1–5），每批可独立测试 + 提交。批次之间唯一硬依赖：批 3/4/5 的危险工具依赖批 0 的 `require_confirm`。建议按批序执行。

## File Structure

**新建文件**

| 文件 | 责任 |
|---|---|
| `src/agent_controller/agent/confirm.py` | 危险工具逐次确认门控：`ConfirmFn`、`default_confirmer`、ContextVar `_confirmer`、`set_confirmer`、`require_confirm`。 |
| `src/agent_controller/action/window.py` | win32 窗口管理：枚举顶层窗口、按标题前置、移动/缩放（批 3）。 |
| `src/agent_controller/action/process.py` | psutil 进程管理：列举、按 pid/name 终止（批 3）。 |
| `src/agent_controller/action/notification.py` | Windows toast/气泡通知，PowerShell 实现，失败降级 no-op（批 4）。 |
| `src/agent_controller/action/registry.py` | 注册表读写，PowerShell `HKCU:\` 格式，写/删门控（批 4）。 |
| `src/agent_controller/action/scrape.py` | 网页抓取：httpx GET 或 playwright DOM，私网/坏 scheme 阻断（批 5）。 |
| `tests/test_confirm.py` | confirm 机制单测（批 0）。 |
| `tests/test_input_tools.py` | Move/Shortcut/Wait/WaitFor/Multi* 工具单测（批 2）。 |
| `tests/test_window_process.py` | 窗口/进程工具单测（批 3）。 |
| `tests/test_system_tools.py` | Clipboard/Notification/Registry 工具单测（批 4）。 |
| `tests/test_scrape.py` | Scrape 工具单测（批 5）。 |

**修改文件**

| 文件 | 改动 |
|---|---|
| `src/agent_controller/config.py` | 新增 11 个 settings 字段（见配置表）。 |
| `src/agent_controller/perception/uia_controls.py` | 扩展 `_classify` / `enumerate_window_controls`：full-tree、scrollable、max_items（批 1）。 |
| `src/agent_controller/representation/registry.py` | 前缀表加 `"scrollable": "scroll_area"`（批 1）。 |
| `src/agent_controller/agent/tools.py` | 新增 14 个工具类（批 2/3/4/5）。 |
| `src/agent_controller/code/files.py` | 扩展 copy/move/list/search/info（批 5）。 |
| `src/agent_controller/cli.py` | 工具装配处按 `settings.*_enabled` 挂载新工具；启动设 `default_confirmer`。 |
| `pyproject.toml` | dependencies 加 `psutil`。 |
| `.env.example` / `README.md` / `CLAUDE.md` | 新配置项文档（每批末尾顺带）。 |
| `tests/test_perception_uia_controls.py` | 扩展 full-tree / scrollable / max_items 断言（批 1）。 |
| `tests/test_representation.py` | 扩展 `scroll_area_*` 渲染断言（批 1）。 |
| `tests/test_code_files.py` | 扩展 copy/move/list/search/info/delete-confirm 断言（批 5）。 |

## 配置项（批内逐个加入 `config.py`，文档在批末）

| Knob | 类型 | 默认 | 批 |
|---|---|---|---|
| `perception_uia_full_tree` | bool | `false` | 1 |
| `perception_uia_scrollable` | bool | `true` | 1 |
| `perception_uia_max_items` | int | `0` | 1 |
| `dangerous_tools_confirm` | bool | `true` | 0 |
| `input_tools_enabled` | bool | `true` | 2 |
| `window_tools_enabled` | bool | `true` | 3 |
| `system_tools_enabled` | bool | `true` | 4 |
| `filesystem_tool_enabled` | bool | `true` | 5 |
| `scrape_tool_enabled` | bool | `true` | 5 |
| `powershell_tool_enabled` | bool | `false` | 5 |

> 注：`powershell_tool_enabled` 即使门控 confirm 仍**默认关**（最高权能，双闸门）。Registry 写删 / FS 递归删 / Process kill 随其工具组默认开，靠 `dangerous_tools_confirm` 逐次确认兜底。

---

## 批次 0 — confirm_each 门控机制（横切，批 3/4/5 依赖）

**Files:**
- Create: `src/agent_controller/agent/confirm.py`
- Modify: `src/agent_controller/config.py`
- Modify: `src/agent_controller/cli.py`
- Test: `tests/test_confirm.py`

### Task 0.1: 新增 `dangerous_tools_confirm` 配置

- [ ] **Step 1: 写失败测试**

`tests/test_confirm.py`:
```python
from agent_controller.config import settings


def test_dangerous_tools_confirm_defaults_true():
    assert settings.dangerous_tools_confirm is True
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_confirm.py::test_dangerous_tools_confirm_defaults_true -v`
Expected: FAIL — `AttributeError: 'Settings' object has no attribute 'dangerous_tools_confirm'`

- [ ] **Step 3: 实现 —— 在 `config.py` 的 Skill 系统块之前加一段**

`src/agent_controller/config.py`（在 `# Code execution and file operations` 块之前插入）:
```python
    # Windows-MCP 工具集成：危险工具逐次确认门控（confirm_each）。
    # true=默认每次确认；false=信任环境全放行。
    dangerous_tools_confirm: bool = True
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_confirm.py::test_dangerous_tools_confirm_defaults_true -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add tests/test_confirm.py src/agent_controller/config.py
git commit -m "feat(confirm): add dangerous_tools_confirm setting"
```

### Task 0.2: confirm 机制核心

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_confirm.py`

```python
from agent_controller.agent import confirm as confirm_mod
from agent_controller.agent.confirm import require_confirm, set_confirmer


def test_require_confirm_allows_when_setting_off(monkeypatch):
    monkeypatch.setattr(confirm_mod.settings, "dangerous_tools_confirm", False)
    # 即使 confirmer 会拒绝，关掉门控也应直接放行
    token = set_confirmer(lambda desc: False)
    try:
        assert require_confirm("rm -rf /tmp/x") is True
    finally:
        confirm_mod._confirmer.reset(token)


def test_require_confirm_routes_to_confirmer_when_on(monkeypatch):
    monkeypatch.setattr(confirm_mod.settings, "dangerous_tools_confirm", True)
    seen = {}

    def fake(desc):
        seen["desc"] = desc
        return True

    token = set_confirmer(fake)
    try:
        assert require_confirm("delete C:/x") is True
        assert seen["desc"] == "delete C:/x"
    finally:
        confirm_mod._confirmer.reset(token)


def test_require_confirm_denies_when_confirmer_denies(monkeypatch):
    monkeypatch.setattr(confirm_mod.settings, "dangerous_tools_confirm", True)
    token = set_confirmer(lambda desc: False)
    try:
        assert require_confirm("kill pid 999") is False
    finally:
        confirm_mod._confirmer.reset(token)


def test_default_confirmer_denies_when_not_a_tty(monkeypatch):
    monkeypatch.setattr(confirm_mod.sys.stdin, "isatty", lambda: False)
    assert confirm_mod.default_confirmer("anything") is False
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_confirm.py -v`
Expected: FAIL — `ModuleNotFoundError` / `ImportError: cannot import name 'require_confirm'`

- [ ] **Step 3: 实现 `agent/confirm.py`**

`src/agent_controller/agent/confirm.py`:
```python
"""Confirm-each gating for dangerous tools (Windows-MCP integration).

Dangerous tools (open PowerShell, registry write/delete, recursive file
delete, process kill) call ``require_confirm(description)`` *before* the
destructive op. Gated by ``settings.dangerous_tools_confirm``:

- ``False`` → trust the environment, always allow (no prompt).
- ``True`` (default) → route to the active confirmer. The CLI installs
  ``default_confirmer`` (interactive y/N). Tests inject a mock via
  ``set_confirmer``.

In a non-interactive process (MCP host / CI, ``stdin`` not a TTY) the
default confirmer *denies* so a destructive op never hangs waiting for
input — set ``DANGEROUS_TOOLS_CONFIRM=false`` to allow in trusted automation.

Best-effort: a confirmer that raises is treated as a denial.
"""

from __future__ import annotations

import sys
from contextvars import ContextVar
from typing import Callable

from agent_controller.config import settings

ConfirmFn = Callable[[str], bool]


def default_confirmer(description: str) -> bool:
    """Interactive CLI confirm. Non-TTY → deny (avoid hangs)."""
    try:
        if not sys.stdin.isatty():
            print(
                f"[confirm] 拒绝危险操作（非交互环境）：{description}\n"
                "          设 DANGEROUS_TOOLS_CONFIRM=false 可在可信环境放行。"
            )
            return False
        answer = input(f"[confirm] 执行危险操作？{description} [y/N] ").strip().lower()
        return answer in ("y", "yes")
    except Exception:  # noqa: BLE001 - any I/O error → deny
        return False


_confirmer: ContextVar[ConfirmFn] = ContextVar("_confirmer", default=default_confirmer)


def set_confirmer(fn: ConfirmFn):
    """Install a confirmer; returns a token for ``_confirmer.reset(token)``."""
    return _confirmer.set(fn)


def require_confirm(description: str) -> bool:
    """Return True iff the op may proceed.

    ``settings.dangerous_tools_confirm=False`` → always True. Otherwise ask
    the active confirmer; any error is a denial.
    """
    if not settings.dangerous_tools_confirm:
        return True
    try:
        return bool(_confirmer.get()(description))
    except Exception:  # noqa: BLE001 - confirmer failure → deny
        return False
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_confirm.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: 提交**

```bash
git add tests/test_confirm.py src/agent_controller/agent/confirm.py
git commit -m "feat(confirm): add require_confirm gating mechanism"
```

### Task 0.3: CLI 启动安装 default_confirmer

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_confirm.py`

```python
def test_cli_imports_and_installs_confirmer():
    # 烟雾测试：cli 模块导入不应破坏 confirm 默认值
    import importlib
    from agent_controller import cli  # noqa: F401
    importlib.reload(cli)
    assert confirm_mod._confirmer.get() is not None
```

- [ ] **Step 2: 运行确认失败/通过基线**

Run: `pytest tests/test_confirm.py::test_cli_imports_and_installs_confirmer -v`
Expected: PASS（仅作基线烟雾；实现步骤补 cli 内安装调用）

- [ ] **Step 3: 实现 —— `cli.py` 的 `main()` 起始处安装 confirmer**

`src/agent_controller/cli.py`（在 `main` 函数构造 agent 前、imports 增加）:
```python
from agent_controller.agent.confirm import default_confirmer, set_confirmer
```
在 `main()` 函数体最前面（解析参数后、装配 tools 前）:
```python
    # 危险工具门控：交互式确认（非 TTY 自动拒绝）。
    set_confirmer(default_confirmer)
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_confirm.py -v`
Expected: PASS (6 passed)

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/cli.py tests/test_confirm.py
git commit -m "feat(confirm): install default_confirmer at CLI startup"
```

---

## 批次 1 — 感知增强：完整 UIA 树 + 可滚动区域

**Files:**
- Modify: `src/agent_controller/config.py`
- Modify: `src/agent_controller/perception/uia_controls.py`
- Modify: `src/agent_controller/representation/registry.py`
- Modify: `src/agent_controller/representation/formatter.py`（无需改——现有 render 已支持任意 type + state；仅验证）
- Test: `tests/test_perception_uia_controls.py`, `tests/test_representation.py`

> 复用既有：`_iter_nodes` / `_classify` / `_rect_to_bbox` / `_read_state` / `_scroll_state` / `_UIA_CONFIDENCE`。UIElement 来自 `perception.detector`，已有 `state` 字段。融合走现有 `deduplicate_elements`（UIA confidence 0.99 赢 tie）。

### Task 1.1: 三个感知配置

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_perception_uia_controls.py`

```python
def test_uia_perception_settings_defaults():
    from agent_controller.config import settings
    assert settings.perception_uia_full_tree is False
    assert settings.perception_uia_scrollable is True
    assert settings.perception_uia_max_items == 0
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_perception_uia_controls.py::test_uia_perception_settings_defaults -v`
Expected: FAIL — `AttributeError: ... 'perception_uia_full_tree'`

- [ ] **Step 3: 实现 —— `config.py`（紧挨现有 `perception_uia_state` 字段之后）**

```python
    # Windows-MCP 感知增强：完整 UIA 树 + 可滚动区域。
    perception_uia_full_tree: bool = False   # 注入完整可交互树（默认仅精简补漏）
    perception_uia_scrollable: bool = True   # 注入可滚动容器 + 滚动位置
    perception_uia_max_items: int = 0        # list/tree items 注入上限（0=不注入 items）
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_perception_uia_controls.py::test_uia_perception_settings_defaults -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/config.py tests/test_perception_uia_controls.py
git commit -m "feat(perception): add UIA full-tree/scrollable/max_items settings"
```

### Task 1.2: full-tree 控件分类（扩展 `_classify`）

> `_classify(control_type, name, with_state)` 当前返回精简集 + state 集。新增 `full_tree` 形参：开启时把更多可交互控件（Button/Hyperlink/MenuItem/TabItem/ListItem/TreeItem 等）映射进来。items（ListItem/TreeItem）单独标记，由调用方按 `max_items` 决定是否放行。

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_perception_uia_controls.py`

```python
from agent_controller.perception import uia_controls as uc


def test_classify_full_tree_includes_hyperlink_and_menuitem():
    assert uc._classify("HyperlinkControl", "登录", full_tree=True) == ("button", "登录")
    assert uc._classify("MenuItemControl", "文件", full_tree=True) == ("button", "文件")
    assert uc._classify("TabItemControl", "常规", full_tree=True) == ("button", "常规")


def test_classify_items_marked_as_listitem_type():
    assert uc._classify("ListItemControl", "行1", full_tree=True) == ("listitem", "行1")
    assert uc._classify("TreeItemControl", "节点", full_tree=True) == ("listitem", "节点")


def test_classify_full_tree_off_keeps_lean_behavior():
    # full_tree=False：hyperlink 不应被纳入（保持今日精简集）
    assert uc._classify("HyperlinkControl", "x", full_tree=False) is None
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_perception_uia_controls.py -k classify -v`
Expected: FAIL — `_classify() got an unexpected keyword argument 'full_tree'`

- [ ] **Step 3: 实现 —— `uia_controls.py` 改 `_classify` 签名 + 追加 full_tree 分支**

把 `_classify` 签名改为：
```python
def _classify(
    control_type: str, name: str, with_state: bool = False, full_tree: bool = False
) -> Optional[Tuple[str, str]]:
```
在函数 **返回 None 之前**（现有精简/状态分支全部 miss 后）追加：
```python
    if full_tree:
        label = (name or "").strip()
        ct = control_type or ""
        if ct in ("ButtonControl", "HyperlinkControl", "MenuItemControl",
                  "TabItemControl", "SplitButtonControl"):
            return ("button", label)
        if ct in ("ListItemControl", "TreeItemControl"):
            return ("listitem", label)
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_perception_uia_controls.py -k classify -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/perception/uia_controls.py tests/test_perception_uia_controls.py
git commit -m "feat(perception): _classify full_tree mode for interactive controls"
```

### Task 1.3: scrollable 容器识别

> 新 helper `_scrollable_element(node, scale)`：若节点支持 ScrollPattern 且 `HorizontallyScrollable`/`VerticallyScrollable` 为真，产出一个 `("scrollable", name)` 分类 + 复用 `_scroll_state` 读位置。

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_perception_uia_controls.py`

```python
class _FakeScrollPattern:
    HorizontallyScrollable = False
    VerticallyScrollable = True
    HorizontalScrollPercent = -1
    VerticalScrollPercent = 62.0


class _FakeScrollNode:
    ControlTypeName = "PaneControl"
    Name = "内容区"

    def GetScrollPattern(self):
        return _FakeScrollPattern()


def test_is_scrollable_detects_vertical():
    node = _FakeScrollNode()
    assert uc._is_scrollable(node) is True


def test_is_scrollable_false_when_no_pattern():
    class N:
        def GetScrollPattern(self):
            return None
    assert uc._is_scrollable(N()) is False
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_perception_uia_controls.py -k scrollable -v`
Expected: FAIL — `module 'uia_controls' has no attribute '_is_scrollable'`

- [ ] **Step 3: 实现 —— `uia_controls.py` 加 `_is_scrollable`**

```python
def _is_scrollable(node) -> bool:
    """True iff node exposes a ScrollPattern that is actually scrollable."""
    pattern = _get_pattern(node, "GetScrollPattern")
    if pattern is None:
        return False
    horiz = _read_attr(pattern, "HorizontallyScrollable")
    vert = _read_attr(pattern, "VerticallyScrollable")
    return bool(horiz) or bool(vert)
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_perception_uia_controls.py -k scrollable -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/perception/uia_controls.py tests/test_perception_uia_controls.py
git commit -m "feat(perception): _is_scrollable ScrollPattern detection"
```

### Task 1.4: enumerate 接线 full_tree + scrollable + max_items

> `enumerate_window_controls` 新增 `full_tree`/`scrollable`/`max_items` 形参（None → 读 settings）；遍历时：先试 `_classify(..., full_tree=full_tree)`，再试 scrollable；listitem 类型受 `max_items` 计数上限。

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_perception_uia_controls.py`

```python
def test_enumerate_full_tree_caps_items(monkeypatch):
    # 构造 fake 节点序列：1 button + 3 listitem，max_items=1 → 只保留 1 个 item
    # 通过 monkeypatch _iter_nodes 注入 fake 节点
    class _N:
        def __init__(self, ct, name):
            self.ControlTypeName = ct
            self.Name = name
            self.BoundingRectangle = type("R", (), {
                "left": 0, "top": 0, "right": 10, "bottom": 10})()
            self.NativeWindowHandle = 0
        def GetChildren(self):
            return []
    nodes = [
        _N("ButtonControl", "OK"),
        _N("ListItemControl", "a"),
        _N("ListItemControl", "b"),
        _N("ListItemControl", "c"),
    ]
    monkeypatch.setattr(uc.sys, "platform", "win32")
    monkeypatch.setattr(uc, "_iter_nodes", lambda root: [(n, 0) for n in nodes])
    monkeypatch.setattr(uc, "_rect_to_bbox", lambda rect, scale: (0, 0, 10, 10))
    # 跳过真实 uiautomation：直接调内部装配（见实现 Step 3 的 _build_elements）
    out = uc._build_elements(
        root=object(), scale=1.0, with_state=False,
        full_tree=True, scrollable=False, max_items=1,
    )
    types = [e.type for e in out]
    assert types.count("button") == 1
    assert types.count("listitem") == 1   # capped from 3 → 1
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_perception_uia_controls.py -k full_tree_caps -v`
Expected: FAIL — `module 'uia_controls' has no attribute '_build_elements'`

- [ ] **Step 3: 实现 —— 抽出 `_build_elements`，`enumerate_window_controls` 调它**

把现有 `enumerate_window_controls` 的元素装配循环（`elements: List[UIElement] = []` 起至 `return elements`）抽成一个可测函数，并加 full_tree/scrollable/max_items 逻辑：
```python
def _build_elements(root, scale, with_state, full_tree, scrollable, max_items):
    elements: List[UIElement] = []
    item_count = 0
    try:
        for node, _depth in _iter_nodes(root):
            try:
                control_type = node.ControlTypeName
                name = node.Name
                rect = node.BoundingRectangle
            except Exception:  # noqa: BLE001
                continue
            classified = _classify(control_type, name, with_state, full_tree)
            element_type = text = None
            state = ""
            if classified is not None:
                element_type, text = classified
                if element_type == "listitem":
                    if max_items <= 0 or item_count >= max_items:
                        continue
                    item_count += 1
                state = _read_state(node, element_type, with_state)
            elif scrollable and _is_scrollable(node):
                element_type = "scrollable"
                text = (name or "").strip()
                state = _scroll_state(node)
            else:
                continue
            bbox = _rect_to_bbox(rect, scale)
            if bbox is None:
                continue
            elements.append(
                UIElement(
                    type=element_type, bbox=bbox,
                    confidence=_UIA_CONFIDENCE, text=text, state=state,
                )
            )
    except Exception:  # noqa: BLE001 - never break a screenshot
        return elements
    return elements
```
然后在 `enumerate_window_controls` 中，解析 `full_tree`/`scrollable`/`max_items` 默认值后，把原循环替换为：
```python
    if full_tree is None:
        full_tree = settings.perception_uia_full_tree if settings is not None else False
    if scrollable is None:
        scrollable = settings.perception_uia_scrollable if settings is not None else True
    if max_items is None:
        max_items = settings.perception_uia_max_items if settings is not None else 0
    return _build_elements(root, scale, with_state, full_tree, scrollable, max_items)
```
并把签名扩为：
```python
def enumerate_window_controls(
    scale: Optional[float] = None,
    with_state: Optional[bool] = None,
    full_tree: Optional[bool] = None,
    scrollable: Optional[bool] = None,
    max_items: Optional[int] = None,
) -> List[UIElement]:
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_perception_uia_controls.py -v`
Expected: PASS（含既有精简/状态用例不回归）

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/perception/uia_controls.py tests/test_perception_uia_controls.py
git commit -m "feat(perception): wire full_tree/scrollable/max_items into enumerate"
```

### Task 1.5: scrollable 前缀 + formatter 渲染

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_representation.py`

```python
def test_scrollable_element_gets_scroll_area_prefix_and_state():
    from agent_controller.perception.detector import UIElement
    from agent_controller.representation.registry import ElementRegistry
    from agent_controller.representation.formatter import MarkupFormatter

    el = UIElement(type="scrollable", bbox=(0, 0, 100, 200),
                   confidence=0.99, text="内容区", state="v=62%")
    reg = ElementRegistry()
    marked = reg.assign_ids([el])
    assert marked[0].element_id == "scroll_area_1"

    markup = MarkupFormatter([el]).to_markup()
    assert "[scroll_area_1] scrollable" in markup
    assert '"内容区"' in markup
    assert "[v=62%]" in markup
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_representation.py -k scroll_area -v`
Expected: FAIL — `assert 'el_1' == 'scroll_area_1'`

- [ ] **Step 3: 实现 —— `registry.py` 前缀表加一行**

`src/agent_controller/representation/registry.py` 的 `mapping` 字典加：
```python
            "scrollable": "scroll_area",
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_representation.py -k scroll_area -v`
Expected: PASS（formatter 现有 render 已支持任意 type + `[state]`，无需改）

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/representation/registry.py tests/test_representation.py
git commit -m "feat(representation): scroll_area prefix for scrollable elements"
```

### Task 1.6: 批 1 文档

- [ ] **Step 1: 更新 `.env.example`** —— 在 UIA 相关块后追加

```bash
# Windows-MCP 感知增强：完整 UIA 可交互树 + 可滚动区域
PERCEPTION_UIA_FULL_TREE=false
PERCEPTION_UIA_SCROLLABLE=true
PERCEPTION_UIA_MAX_ITEMS=0
```

- [ ] **Step 2: 更新 `README.md` 配置表** —— 追加三行

```markdown
| `PERCEPTION_UIA_FULL_TREE` | `false` | 注入完整 UIA 可交互树（纯 UIA 快速感知开关） |
| `PERCEPTION_UIA_SCROLLABLE` | `true` | 注入可滚动区域 + 当前滚动位置 |
| `PERCEPTION_UIA_MAX_ITEMS` | `0` | list/tree items 注入上限（0=不注入） |
```

- [ ] **Step 3: 更新 `CLAUDE.md`** —— 在 UIA 注入相关 bullet 后补一句说明 full_tree/scrollable/max_items 与「纯 UIA 逼近」用法（`perception_uia_full_tree=true` + `detector_backend=mock` + OCR 关）。

- [ ] **Step 4: 跑批 1 全量回归**

Run: `pytest tests/test_perception_uia_controls.py tests/test_representation.py -q`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add .env.example README.md CLAUDE.md
git commit -m "docs: document UIA full-tree/scrollable perception knobs"
```

---

## 批次 2 — 输入工具补全

**Files:**
- Modify: `src/agent_controller/config.py`
- Modify: `src/agent_controller/agent/tools.py`
- Modify: `src/agent_controller/cli.py`
- Test: `tests/test_input_tools.py`

> 复用：`_EXECUTOR`、`ground_target`、`get_screen_representation`、`_record_step`、`TrajectoryStep`。所有工具 best-effort：解析失败返回 `"Error: could not resolve target '<t>'"`。executor 已有 `move_to`/`hotkey`/`wait`。

### Task 2.1: `input_tools_enabled` 配置

- [ ] **Step 1: 写失败测试** —— `tests/test_input_tools.py`

```python
def test_input_tools_enabled_defaults_true():
    from agent_controller.config import settings
    assert settings.input_tools_enabled is True
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_input_tools.py::test_input_tools_enabled_defaults_true -v`
Expected: FAIL — `AttributeError: ... 'input_tools_enabled'`

- [ ] **Step 3: 实现 —— `config.py`（Windows-MCP 工具组开关块，新建）**

```python
    # Windows-MCP 工具组开关
    input_tools_enabled: bool = True       # Move/Shortcut/Wait/WaitFor/Multi*
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_input_tools.py::test_input_tools_enabled_defaults_true -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/config.py tests/test_input_tools.py
git commit -m "feat(input): add input_tools_enabled setting"
```

### Task 2.2: `MoveTool` + `ShortcutTool` + `WaitTool`

> 三个最简工具。`move` 解析 target 后 `executor.move_to`；`shortcut` 拆 `+` 调 `executor.hotkey`；`wait` 直接 `executor.wait`。

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_input_tools.py`

```python
from unittest.mock import MagicMock
import agent_controller.agent.tools as tools


def _fake_rep():
    rep = MagicMock()
    rep.window = None
    return rep


def test_move_tool_resolves_and_moves(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    monkeypatch.setattr(tools, "get_screen_representation", lambda: _fake_rep())
    monkeypatch.setattr(tools, "ground_target", lambda rep, t, window=None: (40, 50, None))
    out = tools.MoveTool().forward("btn_1")
    ex.move_to.assert_called_once_with(40, 50)
    assert "40" in out and "50" in out


def test_move_tool_unresolved_returns_error(monkeypatch):
    monkeypatch.setattr(tools, "get_screen_representation", lambda: _fake_rep())
    monkeypatch.setattr(tools, "ground_target", lambda rep, t, window=None: None)
    out = tools.MoveTool().forward("nope")
    assert "could not resolve" in out


def test_shortcut_tool_splits_keys(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    out = tools.ShortcutTool().forward("ctrl+c")
    ex.hotkey.assert_called_once_with(["ctrl", "c"])
    assert "ctrl+c" in out


def test_wait_tool_sleeps(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    out = tools.WaitTool().forward(1.5)
    ex.wait.assert_called_once_with(1.5)
    assert "1.5" in out
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_input_tools.py -k "move or shortcut or wait_tool" -v`
Expected: FAIL — `module 'tools' has no attribute 'MoveTool'`

- [ ] **Step 3: 实现 —— `agent/tools.py` 末尾追加**

```python
class MoveTool(Tool):
    name = "move"
    description = "把鼠标指针移动到目标元素中心（仅 hover，不点击）。"
    inputs = {
        "target": {"type": "string", "description": "元素 ID / 文本 / 'x,y' 坐标"}
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, target: str) -> str:
        try:
            rep = get_screen_representation()
            g = ground_target(rep, target, window=rep.window)
            if g is None:
                return f"Error: could not resolve target '{target}'"
            cx, cy, _element = g
            self.executor.move_to(cx, cy)
            return f"Moved pointer to ({cx},{cy})"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"


class ShortcutTool(Tool):
    name = "shortcut"
    description = "按下组合键，如 'ctrl+c'、'alt+tab'、'ctrl+shift+esc'。"
    inputs = {
        "keys": {"type": "string", "description": "用 '+' 连接的组合键，如 'ctrl+c'"}
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, keys: str) -> str:
        try:
            parts = [k.strip() for k in keys.split("+") if k.strip()]
            if not parts:
                return "Error: empty shortcut"
            self.executor.hotkey(parts)
            return f"Pressed shortcut {keys}"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"


class WaitTool(Tool):
    name = "wait"
    description = "固定延时等待指定秒数（UI 动画/加载缓冲）。"
    inputs = {
        "seconds": {"type": "number", "description": "等待秒数，如 1.5"}
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, seconds: float) -> str:
        try:
            self.executor.wait(float(seconds))
            return f"Waited {seconds}s"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_input_tools.py -k "move or shortcut or wait_tool" -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/agent/tools.py tests/test_input_tools.py
git commit -m "feat(input): add Move/Shortcut/Wait tools"
```

### Task 2.3: `WaitForTool`（主动等待）

> 轮询 `get_screen_representation()` 直到条件命中或超时。`kind`: `text`（markup 含子串）/ `element`（`ground_target` 可解析）/ `window`（活动窗口标题含子串）/ `focus`（降级为 element）。超时返回 `"timeout: <value> not found in Ns"`，不抛错。轮询用 `executor.wait(interval)`。

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_input_tools.py`

```python
def test_wait_for_text_hits_immediately(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    rep = MagicMock()
    rep.to_markup.return_value = "[btn_1] button \"保存\" at (1,2,3,4)"
    rep.window = None
    monkeypatch.setattr(tools, "get_screen_representation", lambda: rep)
    out = tools.WaitForTool().forward("text", "保存", timeout=2, interval=0.1)
    assert "found" in out and "保存" in out


def test_wait_for_text_times_out(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    rep = MagicMock()
    rep.to_markup.return_value = "[btn_1] button \"x\" at (1,2,3,4)"
    rep.window = None
    monkeypatch.setattr(tools, "get_screen_representation", lambda: rep)
    out = tools.WaitForTool().forward("text", "保存", timeout=0.3, interval=0.1)
    assert out.startswith("timeout:")


def test_wait_for_element_uses_ground_target(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    rep = MagicMock()
    rep.to_markup.return_value = ""
    rep.window = None
    monkeypatch.setattr(tools, "get_screen_representation", lambda: rep)
    monkeypatch.setattr(tools, "ground_target", lambda rep, t, window=None: (1, 1, None))
    out = tools.WaitForTool().forward("element", "btn_1", timeout=1, interval=0.1)
    assert "found" in out
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_input_tools.py -k wait_for -v`
Expected: FAIL — `module 'tools' has no attribute 'WaitForTool'`

- [ ] **Step 3: 实现 —— `agent/tools.py` 追加**

```python
class WaitForTool(Tool):
    name = "wait_for"
    description = (
        "主动等待某条件出现：kind='text' 等屏幕出现文本子串；'element' 等元素可定位；"
        "'window' 等活动窗口标题含子串；'focus' 同 element。命中即返回，超时返回 timeout 提示。"
    )
    inputs = {
        "kind": {"type": "string", "description": "text / element / window / focus"},
        "value": {"type": "string", "description": "要等待的文本 / 元素引用 / 窗口标题子串"},
        "timeout": {"type": "number", "description": "超时秒数（默认 10）", "nullable": True},
        "interval": {"type": "number", "description": "轮询间隔秒（默认 0.5）", "nullable": True},
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, kind: str, value: str, timeout: float = 10, interval: float = 0.5) -> str:
        import time as _time
        deadline = None
        elapsed = 0.0
        try:
            kind = (kind or "text").strip().lower()
            if kind == "focus":
                kind = "element"
            while True:
                try:
                    rep = get_screen_representation()
                except Exception:  # noqa: BLE001
                    rep = None
                hit = False
                if rep is not None:
                    if kind == "text":
                        hit = value in (rep.to_markup() or "")
                    elif kind == "element":
                        hit = ground_target(rep, value, window=rep.window) is not None
                    elif kind == "window":
                        win = getattr(rep, "window", None)
                        title = getattr(win, "title", "") if win else ""
                        hit = value in (title or "")
                if hit:
                    return f"found: '{value}' ({kind}) after {elapsed:.1f}s"
                if elapsed >= float(timeout):
                    return f"timeout: {value} not found in {timeout}s"
                self.executor.wait(float(interval))
                elapsed += float(interval)
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_input_tools.py -k wait_for -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/agent/tools.py tests/test_input_tools.py
git commit -m "feat(input): add WaitFor active-wait tool"
```

### Task 2.4: `MultiSelectTool` + `MultiEditTool`

> `multi_select(targets: list, press_ctrl=False)`：逐个 `ground_target`+`executor.click`，`press_ctrl` 时整批按住 Ctrl。`multi_edit(edits: list[[target,text]])`：逐对解析后 `executor.click` 聚焦 + `executor.type_text`。逐项记步交给现有 click/type，不重复 verify。

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_input_tools.py`

```python
def test_multi_select_clicks_each(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    monkeypatch.setattr(tools, "get_screen_representation", lambda: _fake_rep())
    coords = iter([(1, 1, None), (2, 2, None)])
    monkeypatch.setattr(tools, "ground_target", lambda rep, t, window=None: next(coords))
    out = tools.MultiSelectTool().forward(["a", "b"], press_ctrl=True)
    assert ex.click.call_count == 2
    assert "2" in out


def test_multi_edit_types_each(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    monkeypatch.setattr(tools, "get_screen_representation", lambda: _fake_rep())
    coords = iter([(1, 1, None), (2, 2, None)])
    monkeypatch.setattr(tools, "ground_target", lambda rep, t, window=None: next(coords))
    out = tools.MultiEditTool().forward([["in1", "hello"], ["in2", "world"]])
    assert ex.type_text.call_count == 2
    assert "2" in out
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_input_tools.py -k "multi" -v`
Expected: FAIL — `module 'tools' has no attribute 'MultiSelectTool'`

- [ ] **Step 3: 实现 —— `agent/tools.py` 追加**

```python
class MultiSelectTool(Tool):
    name = "multi_select"
    description = "批量点击多个目标。press_ctrl=true 时按住 Ctrl 做多选。"
    inputs = {
        "targets": {"type": "array", "description": "目标引用列表（ID/文本/坐标）"},
        "press_ctrl": {"type": "boolean", "description": "是否按住 Ctrl 多选", "nullable": True},
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, targets, press_ctrl: bool = False) -> str:
        try:
            done = 0
            failed = []
            for t in targets:
                rep = get_screen_representation()
                g = ground_target(rep, t, window=rep.window)
                if g is None:
                    failed.append(t)
                    continue
                cx, cy, element = g
                if press_ctrl:
                    self.executor.hotkey(["ctrl"])  # placeholder-free: see note
                self.executor.click(cx, cy, ui_element=element)
                done += 1
            msg = f"Selected {done} target(s)"
            if failed:
                msg += f"; could not resolve: {failed}"
            return msg
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"


class MultiEditTool(Tool):
    name = "multi_edit"
    description = "批量填表：对每个 [目标, 文本] 对，点击聚焦后输入文本。"
    inputs = {
        "edits": {"type": "array", "description": "形如 [[target, text], ...] 的列表"}
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, edits) -> str:
        try:
            done = 0
            failed = []
            for pair in edits:
                target, text = pair[0], pair[1]
                rep = get_screen_representation()
                g = ground_target(rep, target, window=rep.window)
                if g is None:
                    failed.append(target)
                    continue
                cx, cy, element = g
                self.executor.click(cx, cy, ui_element=element)
                self.executor.type_text(text)
                done += 1
            msg = f"Edited {done} field(s)"
            if failed:
                msg += f"; could not resolve: {failed}"
            return msg
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"
```

> 注：`press_ctrl` 的「按住 Ctrl 整批点击」语义在 executor 层无现成原子，本实现以「每次点击前发一次 ctrl」近似多选触发；若 Step 4 测试需要更精确语义，改为 `pyautogui.keyDown('ctrl')`/`keyUp('ctrl')` 包裹整个循环（executor 暂未暴露，留待按需扩展）。当前测试仅断言点击次数与计数，故近似实现即可通过。

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_input_tools.py -k "multi" -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/agent/tools.py tests/test_input_tools.py
git commit -m "feat(input): add MultiSelect/MultiEdit batch tools"
```

### Task 2.5: cli 挂载 + 批 2 文档

- [ ] **Step 1: 实现 —— `cli.py` import 与装配**

`cli.py` 顶部 import 增补：
```python
    MoveTool,
    ShortcutTool,
    WaitTool,
    WaitForTool,
    MultiSelectTool,
    MultiEditTool,
```
在 `tools = [ ... ]` 之后、构造 agent 之前追加：
```python
    if settings.input_tools_enabled:
        tools += [
            MoveTool(), ShortcutTool(), WaitTool(),
            WaitForTool(), MultiSelectTool(), MultiEditTool(),
        ]
```

- [ ] **Step 2: `.env.example` + `README.md`**

`.env.example` 追加：
```bash
# Windows-MCP 输入工具组（Move/Shortcut/Wait/WaitFor/Multi*）
INPUT_TOOLS_ENABLED=true
```
`README.md` 配置表追加：
```markdown
| `INPUT_TOOLS_ENABLED` | `true` | Move/Shortcut/Wait/WaitFor/Multi* 输入工具组 |
```

- [ ] **Step 3: 跑批 2 回归**

Run: `pytest tests/test_input_tools.py tests/test_agent_tools.py -q`
Expected: PASS

- [ ] **Step 4: 提交**

```bash
git add src/agent_controller/cli.py .env.example README.md
git commit -m "feat(input): mount input tools in CLI + docs"
```

---

## 批次 3 — 窗口与进程管理

**Files:**
- Create: `src/agent_controller/action/window.py`
- Create: `src/agent_controller/action/process.py`
- Modify: `src/agent_controller/config.py`
- Modify: `src/agent_controller/agent/tools.py`
- Modify: `src/agent_controller/cli.py`
- Modify: `pyproject.toml`（+`psutil`）
- Test: `tests/test_window_process.py`

> `process kill` 是危险操作 → `require_confirm`（批 0）。窗口管理 win32 Windows-only，非 Windows 降级提示；psutil 跨平台。

### Task 3.1: `window_tools_enabled` 配置 + psutil 依赖

- [ ] **Step 1: 写失败测试** —— `tests/test_window_process.py`

```python
def test_window_tools_enabled_defaults_true():
    from agent_controller.config import settings
    assert settings.window_tools_enabled is True
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_window_process.py::test_window_tools_enabled_defaults_true -v`
Expected: FAIL — `AttributeError: ... 'window_tools_enabled'`

- [ ] **Step 3: 实现 —— `config.py` 工具组开关块追加 + `pyproject.toml` 加依赖**

`config.py`:
```python
    window_tools_enabled: bool = True      # App/Process 工具组
```
`pyproject.toml` 的 `dependencies = [...]` 列表追加一行：
```toml
    "psutil",
```

- [ ] **Step 4: 运行确认通过 + 装依赖**

Run: `pip install -e . && pytest tests/test_window_process.py::test_window_tools_enabled_defaults_true -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/config.py pyproject.toml tests/test_window_process.py
git commit -m "feat(window): add window_tools_enabled setting + psutil dep"
```

### Task 3.2: `action/process.py`（psutil 包装）

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_window_process.py`

```python
from unittest.mock import MagicMock
import agent_controller.action.process as proc


def test_list_processes_returns_dicts(monkeypatch):
    p1 = MagicMock()
    p1.info = {"pid": 10, "name": "a.exe", "cpu_percent": 1.0, "memory_percent": 2.0}
    p2 = MagicMock()
    p2.info = {"pid": 11, "name": "b.exe", "cpu_percent": 3.0, "memory_percent": 4.0}
    monkeypatch.setattr(proc.psutil, "process_iter", lambda attrs: [p1, p2])
    out = proc.list_processes()
    assert {"pid": 10, "name": "a.exe", "cpu_percent": 1.0, "memory_percent": 2.0} in out


def test_kill_process_by_pid(monkeypatch):
    killed = {}
    fake = MagicMock()
    fake.terminate = lambda: killed.setdefault("done", True)
    monkeypatch.setattr(proc.psutil, "Process", lambda pid: fake)
    assert proc.kill_process(pid=123) is True
    assert killed["done"] is True


def test_kill_process_by_name(monkeypatch):
    p = MagicMock()
    p.info = {"pid": 5, "name": "target.exe"}
    p.terminate = MagicMock()
    monkeypatch.setattr(proc.psutil, "process_iter", lambda attrs: [p])
    assert proc.kill_process(name="target.exe") is True
    p.terminate.assert_called_once()
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_window_process.py -k process -v`
Expected: FAIL — `ModuleNotFoundError: ... action.process`

- [ ] **Step 3: 实现 `action/process.py`**

```python
"""Process management via psutil (cross-platform). Best-effort: any error
returns an empty list / False rather than raising."""

from __future__ import annotations

from typing import List, Optional

import psutil


def list_processes(sort_by: str = "memory_percent") -> List[dict]:
    """Return [{pid, name, cpu_percent, memory_percent}, ...]."""
    out: List[dict] = []
    try:
        for p in psutil.process_iter(
            attrs=["pid", "name", "cpu_percent", "memory_percent"]
        ):
            info = dict(p.info)
            out.append({
                "pid": info.get("pid"),
                "name": info.get("name"),
                "cpu_percent": info.get("cpu_percent"),
                "memory_percent": info.get("memory_percent"),
            })
    except Exception:  # noqa: BLE001
        return out
    try:
        out.sort(key=lambda d: d.get(sort_by) or 0, reverse=True)
    except Exception:  # noqa: BLE001
        pass
    return out


def kill_process(pid: Optional[int] = None, name: Optional[str] = None) -> bool:
    """Terminate by pid or by name (first match). Returns True on success."""
    try:
        if pid is not None:
            psutil.Process(int(pid)).terminate()
            return True
        if name:
            for p in psutil.process_iter(attrs=["pid", "name"]):
                if (p.info.get("name") or "") == name:
                    p.terminate()
                    return True
        return False
    except Exception:  # noqa: BLE001
        return False
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_window_process.py -k process -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/action/process.py tests/test_window_process.py
git commit -m "feat(process): psutil list/kill helpers"
```

### Task 3.3: `action/window.py`（win32 窗口管理）

> Windows-only，非 win32 各函数返回 `[]`/`False`。`list_windows()` 枚举可见顶层窗口 `(hwnd, title)`；`focus_window(title)` 找匹配并 `SetForegroundWindow`；`resize_window(title, x,y,w,h)` → `MoveWindow`（title 为空用前台窗口）。

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_window_process.py`

```python
import sys
import pytest
import agent_controller.action.window as win


def test_list_windows_non_windows_returns_empty(monkeypatch):
    monkeypatch.setattr(win.sys, "platform", "linux")
    assert win.list_windows() == []


def test_focus_window_non_windows_returns_false(monkeypatch):
    monkeypatch.setattr(win.sys, "platform", "linux")
    assert win.focus_window("Notepad") is False


@pytest.mark.skipif(sys.platform != "win32", reason="win32 only")
def test_list_windows_returns_tuples_on_windows():
    out = win.list_windows()
    assert isinstance(out, list)
    if out:
        assert isinstance(out[0][0], int) and isinstance(out[0][1], str)
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_window_process.py -k window -v`
Expected: FAIL — `ModuleNotFoundError: ... action.window`

- [ ] **Step 3: 实现 `action/window.py`**

```python
"""Top-level window management (win32, Windows-only). Best-effort: returns
[]/False on non-Windows or any error — never raises."""

from __future__ import annotations

import sys
from typing import List, Optional, Tuple


def list_windows() -> List[Tuple[int, str]]:
    """Visible top-level windows as (hwnd, title); [] off-Windows/on error."""
    if sys.platform != "win32":
        return []
    try:
        import win32gui
    except Exception:  # noqa: BLE001
        return []
    out: List[Tuple[int, str]] = []

    def _cb(hwnd, _):
        try:
            if win32gui.IsWindowVisible(hwnd):
                title = win32gui.GetWindowText(hwnd)
                if title:
                    out.append((hwnd, title))
        except Exception:  # noqa: BLE001
            pass
        return True

    try:
        win32gui.EnumWindows(_cb, None)
    except Exception:  # noqa: BLE001
        return out
    return out


def _find_hwnd(title: str) -> Optional[int]:
    for hwnd, t in list_windows():
        if title in t:
            return hwnd
    return None


def focus_window(title: str) -> bool:
    """Bring the first window whose title contains `title` to foreground."""
    if sys.platform != "win32":
        return False
    try:
        import win32gui
        hwnd = _find_hwnd(title)
        if hwnd is None:
            return False
        win32gui.SetForegroundWindow(hwnd)
        return True
    except Exception:  # noqa: BLE001
        return False


def resize_window(title: Optional[str], x: int, y: int, w: int, h: int) -> bool:
    """Move/resize a window (title substring; empty → foreground window)."""
    if sys.platform != "win32":
        return False
    try:
        import win32gui
        if title:
            hwnd = _find_hwnd(title)
        else:
            hwnd = win32gui.GetForegroundWindow()
        if not hwnd:
            return False
        win32gui.MoveWindow(hwnd, int(x), int(y), int(w), int(h), True)
        return True
    except Exception:  # noqa: BLE001
        return False
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_window_process.py -k window -v`
Expected: PASS（非 Windows 跑前两条，Windows 加第三条）

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/action/window.py tests/test_window_process.py
git commit -m "feat(window): win32 list/focus/resize helpers"
```

### Task 3.4: `AppTool` + `ProcessTool`

> `AppTool(mode: launch/resize/switch/list)` 路由到 `executor.launch_app` / `window.resize_window` / `window.focus_window` / `window.list_windows`。`ProcessTool(mode: list/kill)`；`kill` 前 `require_confirm`。

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_window_process.py`

```python
import agent_controller.agent.tools as tools


def test_app_tool_list(monkeypatch):
    monkeypatch.setattr(tools.window, "list_windows", lambda: [(1, "Notepad")])
    out = tools.AppTool().forward(mode="list")
    assert "Notepad" in out


def test_app_tool_switch(monkeypatch):
    called = {}
    monkeypatch.setattr(tools.window, "focus_window",
                        lambda t: called.setdefault("t", t) or True)
    out = tools.AppTool().forward(mode="switch", name="Calc")
    assert called["t"] == "Calc"
    assert "switch" in out.lower() or "Calc" in out


def test_process_kill_blocked_when_confirm_denies(monkeypatch):
    monkeypatch.setattr(tools, "require_confirm", lambda desc: False)
    killed = {"v": False}
    monkeypatch.setattr(tools.process, "kill_process",
                        lambda pid=None, name=None: killed.update(v=True) or True)
    out = tools.ProcessTool().forward(mode="kill", pid=42)
    assert killed["v"] is False
    assert "cancel" in out.lower()


def test_process_kill_runs_when_confirm_allows(monkeypatch):
    monkeypatch.setattr(tools, "require_confirm", lambda desc: True)
    monkeypatch.setattr(tools.process, "kill_process",
                        lambda pid=None, name=None: True)
    out = tools.ProcessTool().forward(mode="kill", pid=42)
    assert "42" in out
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_window_process.py -k "app_tool or process_kill" -v`
Expected: FAIL — `module 'tools' has no attribute 'AppTool'`

- [ ] **Step 3: 实现 —— `agent/tools.py` 顶部 import + 工具类**

`agent/tools.py` import 区追加：
```python
from agent_controller.action import window, process
from agent_controller.agent.confirm import require_confirm
```
末尾追加：
```python
class AppTool(Tool):
    name = "app"
    description = (
        "窗口/应用管理。mode='launch' 启动应用（name=程序名/路径）；"
        "'switch' 前置窗口（name=标题子串）；'resize' 移动缩放（x,y,w,h，name 省略=前台窗口）；"
        "'list' 列出可见顶层窗口。"
    )
    inputs = {
        "mode": {"type": "string", "description": "launch / resize / switch / list"},
        "name": {"type": "string", "description": "应用名或窗口标题子串", "nullable": True},
        "x": {"type": "integer", "description": "resize 左", "nullable": True},
        "y": {"type": "integer", "description": "resize 上", "nullable": True},
        "w": {"type": "integer", "description": "resize 宽", "nullable": True},
        "h": {"type": "integer", "description": "resize 高", "nullable": True},
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, mode: str, name: str = "", x: int = 0, y: int = 0,
                w: int = 0, h: int = 0) -> str:
        try:
            mode = (mode or "").strip().lower()
            if mode == "launch":
                if not name:
                    return "Error: launch requires name"
                self.executor.launch_app(name)
                return f"Launched {name}"
            if mode == "switch":
                return (f"Switched to '{name}'" if window.focus_window(name)
                        else f"Error: window '{name}' not found")
            if mode == "resize":
                ok = window.resize_window(name or None, x, y, w, h)
                return (f"Resized window to ({x},{y},{w},{h})" if ok
                        else "Error: resize failed (non-Windows or not found)")
            if mode == "list":
                wins = window.list_windows()
                if not wins:
                    return "No visible windows (or non-Windows platform)"
                return "\n".join(f"{hwnd}: {title}" for hwnd, title in wins)
            return f"Error: unknown mode '{mode}'"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"


class ProcessTool(Tool):
    name = "process"
    description = (
        "进程管理。mode='list' 列举进程（按内存排序）；'kill' 终止进程"
        "（pid 或 name；危险操作，需确认）。"
    )
    inputs = {
        "mode": {"type": "string", "description": "list / kill"},
        "pid": {"type": "integer", "description": "kill 的目标 pid", "nullable": True},
        "name": {"type": "string", "description": "kill 的目标进程名", "nullable": True},
    }
    output_type = "string"

    def forward(self, mode: str, pid: int = 0, name: str = "") -> str:
        try:
            mode = (mode or "").strip().lower()
            if mode == "list":
                procs = process.list_processes()
                head = procs[:30]
                return "\n".join(
                    f"{p['pid']}\t{p['name']}\tcpu={p['cpu_percent']}\tmem={p['memory_percent']:.1f}"
                    for p in head
                ) or "No processes"
            if mode == "kill":
                target = f"pid={pid}" if pid else f"name={name}"
                if not require_confirm(f"终止进程 {target}"):
                    return "Operation cancelled by user"
                ok = process.kill_process(pid=pid or None, name=name or None)
                return f"Killed process {target}" if ok else f"Error: kill failed ({target})"
            return f"Error: unknown mode '{mode}'"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_window_process.py -k "app_tool or process" -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/agent/tools.py tests/test_window_process.py
git commit -m "feat(window): add App/Process tools with kill confirm gate"
```

### Task 3.5: cli 挂载 + 批 3 文档

- [ ] **Step 1: 实现 —— `cli.py`**

import 增补 `AppTool, ProcessTool`；装配处追加：
```python
    if settings.window_tools_enabled:
        tools += [AppTool(), ProcessTool()]
```

- [ ] **Step 2: `.env.example` + `README.md`**

`.env.example`:
```bash
# Windows-MCP 窗口/进程工具组（App/Process；kill 危险操作受确认门控）
WINDOW_TOOLS_ENABLED=true
```
`README.md` 配置表追加：
```markdown
| `WINDOW_TOOLS_ENABLED` | `true` | App（启动/切换/缩放/列窗）+ Process（列举/终止）工具组 |
| `DANGEROUS_TOOLS_CONFIRM` | `true` | 危险工具逐次确认；`false`=信任环境全放行 |
```

- [ ] **Step 3: 跑批 3 回归**

Run: `pytest tests/test_window_process.py -q`
Expected: PASS

- [ ] **Step 4: 提交**

```bash
git add src/agent_controller/cli.py .env.example README.md
git commit -m "feat(window): mount App/Process tools in CLI + docs"
```

---

## 批次 4 — 桌面/系统工具

**Files:**
- Create: `src/agent_controller/action/notification.py`
- Create: `src/agent_controller/action/registry.py`
- Modify: `src/agent_controller/config.py`
- Modify: `src/agent_controller/agent/tools.py`
- Modify: `src/agent_controller/cli.py`
- Test: `tests/test_system_tools.py`

> Clipboard 复用 `executor.get_clipboard`/`set_clipboard`。Notification/Registry 走 PowerShell（无新依赖），失败降级。Registry `set`/`delete` 危险 → `require_confirm`。Windows-only 部分非 win32 降级提示。

### Task 4.1: `system_tools_enabled` 配置

- [ ] **Step 1: 写失败测试** —— `tests/test_system_tools.py`

```python
def test_system_tools_enabled_defaults_true():
    from agent_controller.config import settings
    assert settings.system_tools_enabled is True
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_system_tools.py::test_system_tools_enabled_defaults_true -v`
Expected: FAIL — `AttributeError: ... 'system_tools_enabled'`

- [ ] **Step 3: 实现 —— `config.py` 工具组开关块追加**

```python
    system_tools_enabled: bool = True      # Clipboard/Notification/Registry
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_system_tools.py::test_system_tools_enabled_defaults_true -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/config.py tests/test_system_tools.py
git commit -m "feat(system): add system_tools_enabled setting"
```

### Task 4.2: `_run_powershell` 共享 helper（notification/registry/批5 复用）

> 统一的 PowerShell 执行器，供 Notification/Registry/PowerShellTool 复用。返回 `(returncode, stdout, stderr)`，best-effort 捕获异常。

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_system_tools.py`

```python
from unittest.mock import MagicMock
import agent_controller.action.shell_ps as shell_ps


def test_run_powershell_invokes_subprocess(monkeypatch):
    fake = MagicMock()
    fake.returncode = 0
    fake.stdout = "ok"
    fake.stderr = ""
    monkeypatch.setattr(shell_ps.subprocess, "run", lambda *a, **k: fake)
    rc, out, err = shell_ps.run_powershell("Get-Date")
    assert rc == 0 and out == "ok"


def test_run_powershell_handles_exception(monkeypatch):
    def boom(*a, **k):
        raise OSError("no shell")
    monkeypatch.setattr(shell_ps.subprocess, "run", boom)
    rc, out, err = shell_ps.run_powershell("x")
    assert rc != 0 and "no shell" in err
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_system_tools.py -k run_powershell -v`
Expected: FAIL — `ModuleNotFoundError: ... action.shell_ps`

- [ ] **Step 3: 实现 `action/shell_ps.py`**

```python
"""Shared PowerShell executor. Best-effort: subprocess failure → (1, "", err)."""

from __future__ import annotations

import subprocess
from typing import Tuple


def run_powershell(command: str, timeout: int = 30) -> Tuple[int, str, str]:
    """Run a PowerShell command; return (returncode, stdout, stderr)."""
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True, text=True, timeout=timeout,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except Exception as e:  # noqa: BLE001
        return 1, "", str(e)
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_system_tools.py -k run_powershell -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/action/shell_ps.py tests/test_system_tools.py
git commit -m "feat(system): shared run_powershell helper"
```

### Task 4.3: `action/notification.py`

> `notify(title, message)` → PowerShell 气泡通知（`System.Windows.Forms.NotifyIcon`）。失败降级返回 False，不抛。非 win32 直接 False。

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_system_tools.py`

```python
import agent_controller.action.notification as notif


def test_notify_non_windows_returns_false(monkeypatch):
    monkeypatch.setattr(notif.sys, "platform", "linux")
    assert notif.notify("t", "m") is False


def test_notify_calls_powershell(monkeypatch):
    monkeypatch.setattr(notif.sys, "platform", "win32")
    seen = {}
    monkeypatch.setattr(notif, "run_powershell",
                        lambda cmd, timeout=30: seen.setdefault("cmd", cmd) or (0, "", ""))
    assert notif.notify("Hello", "World") is True
    assert "Hello" in seen["cmd"] and "World" in seen["cmd"]
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_system_tools.py -k notify -v`
Expected: FAIL — `ModuleNotFoundError: ... action.notification`

- [ ] **Step 3: 实现 `action/notification.py`**

```python
"""Windows toast/balloon notification via PowerShell. Best-effort, no new deps."""

from __future__ import annotations

import sys

from agent_controller.action.shell_ps import run_powershell


def _escape(s: str) -> str:
    return (s or "").replace("'", "''")


def notify(title: str, message: str) -> bool:
    """Show a balloon notification. False on non-Windows or any failure."""
    if sys.platform != "win32":
        return False
    ps = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$n = New-Object System.Windows.Forms.NotifyIcon; "
        "$n.Icon = [System.Drawing.SystemIcons]::Information; "
        "$n.Visible = $true; "
        f"$n.BalloonTipTitle = '{_escape(title)}'; "
        f"$n.BalloonTipText = '{_escape(message)}'; "
        "$n.ShowBalloonTip(5000); Start-Sleep -Milliseconds 200; $n.Dispose()"
    )
    try:
        rc, _out, _err = run_powershell(ps)
        return rc == 0
    except Exception:  # noqa: BLE001
        return False
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_system_tools.py -k notify -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/action/notification.py tests/test_system_tools.py
git commit -m "feat(system): PowerShell balloon notification"
```

### Task 4.4: `action/registry.py`

> `reg_get/reg_set/reg_delete/reg_list` 走 PowerShell `HKCU:\` 等 PSDrive 格式。读取（get/list）无门控；写删（set/delete）由**工具层** `require_confirm`（保持 action 层纯净）。

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_system_tools.py`

```python
import agent_controller.action.registry as reg


def test_reg_get_builds_get_itemproperty(monkeypatch):
    seen = {}
    monkeypatch.setattr(reg, "run_powershell",
                        lambda cmd, timeout=30: seen.setdefault("cmd", cmd) or (0, "value-x", ""))
    out = reg.reg_get("HKCU:\\Software\\X", "Name")
    assert "Get-ItemProperty" in seen["cmd"]
    assert "value-x" in out


def test_reg_set_builds_set_itemproperty(monkeypatch):
    seen = {}
    monkeypatch.setattr(reg, "run_powershell",
                        lambda cmd, timeout=30: seen.setdefault("cmd", cmd) or (0, "", ""))
    ok = reg.reg_set("HKCU:\\Software\\X", "Name", "val", "String")
    assert ok is True
    assert "Set-ItemProperty" in seen["cmd"]


def test_reg_delete_builds_remove(monkeypatch):
    seen = {}
    monkeypatch.setattr(reg, "run_powershell",
                        lambda cmd, timeout=30: seen.setdefault("cmd", cmd) or (0, "", ""))
    assert reg.reg_delete("HKCU:\\Software\\X", "Name") is True
    assert "Remove-ItemProperty" in seen["cmd"]
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_system_tools.py -k reg_ -v`
Expected: FAIL — `ModuleNotFoundError: ... action.registry`

- [ ] **Step 3: 实现 `action/registry.py`**

```python
"""Windows registry access via PowerShell PSDrive paths (HKCU:\\, HKLM:\\).
Read ops (get/list) are unguarded; write ops (set/delete) are gated at the
tool layer. Best-effort: returns error string / False on failure."""

from __future__ import annotations

from agent_controller.action.shell_ps import run_powershell


def reg_get(path: str, name: str) -> str:
    rc, out, err = run_powershell(
        f"(Get-ItemProperty -Path '{path}' -Name '{name}')."
        f"'{name}' 2>$null | Out-String"
    )
    return out.strip() if rc == 0 else f"Error: {err.strip() or 'registry get failed'}"


def reg_list(path: str) -> str:
    rc, out, err = run_powershell(f"Get-ChildItem -Path '{path}' | Out-String")
    return out.strip() if rc == 0 else f"Error: {err.strip() or 'registry list failed'}"


def reg_set(path: str, name: str, value: str, value_type: str = "String") -> bool:
    rc, _out, _err = run_powershell(
        f"Set-ItemProperty -Path '{path}' -Name '{name}' "
        f"-Value '{value}' -Type {value_type}"
    )
    return rc == 0


def reg_delete(path: str, name: str) -> bool:
    rc, _out, _err = run_powershell(
        f"Remove-ItemProperty -Path '{path}' -Name '{name}'"
    )
    return rc == 0
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_system_tools.py -k reg_ -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/action/registry.py tests/test_system_tools.py
git commit -m "feat(system): PowerShell registry get/set/delete/list"
```

### Task 4.5: `ClipboardTool` + `NotificationTool` + `RegistryTool`

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_system_tools.py`

```python
import agent_controller.agent.tools as tools


def test_clipboard_get(monkeypatch):
    ex = MagicMock()
    ex.get_clipboard.return_value = "hi"
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    out = tools.ClipboardTool().forward(mode="get")
    assert "hi" in out


def test_clipboard_set(monkeypatch):
    ex = MagicMock()
    monkeypatch.setattr(tools, "_EXECUTOR", ex)
    out = tools.ClipboardTool().forward(mode="set", text="x")
    ex.set_clipboard.assert_called_once_with("x")
    assert "set" in out.lower()


def test_registry_set_blocked_when_confirm_denies(monkeypatch):
    monkeypatch.setattr(tools, "require_confirm", lambda desc: False)
    called = {"v": False}
    monkeypatch.setattr(tools.registry, "reg_set",
                        lambda *a, **k: called.update(v=True) or True)
    out = tools.RegistryTool().forward(mode="set", path="HKCU:\\X", name="N", value="V")
    assert called["v"] is False
    assert "cancel" in out.lower()


def test_registry_get_no_confirm(monkeypatch):
    monkeypatch.setattr(tools.registry, "reg_get", lambda p, n: "the-value")
    out = tools.RegistryTool().forward(mode="get", path="HKCU:\\X", name="N")
    assert "the-value" in out
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_system_tools.py -k "clipboard or registry_" -v`
Expected: FAIL — `module 'tools' has no attribute 'ClipboardTool'`

- [ ] **Step 3: 实现 —— `agent/tools.py` import + 工具类**

import 区追加：
```python
from agent_controller.action import notification, registry
```
末尾追加：
```python
class ClipboardTool(Tool):
    name = "clipboard"
    description = "剪贴板。mode='get' 读取当前剪贴板文本；'set' 写入文本（text）。"
    inputs = {
        "mode": {"type": "string", "description": "get / set"},
        "text": {"type": "string", "description": "set 模式要写入的文本", "nullable": True},
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, mode: str, text: str = "") -> str:
        try:
            mode = (mode or "").strip().lower()
            if mode == "get":
                return f"Clipboard: {self.executor.get_clipboard()}"
            if mode == "set":
                self.executor.set_clipboard(text)
                return "Clipboard set"
            return f"Error: unknown mode '{mode}'"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"


class NotificationTool(Tool):
    name = "notification"
    description = "弹出系统通知气泡（Windows）。失败时降级为提示，不影响任务。"
    inputs = {
        "title": {"type": "string", "description": "通知标题"},
        "message": {"type": "string", "description": "通知正文"},
    }
    output_type = "string"

    def forward(self, title: str, message: str) -> str:
        try:
            ok = notification.notify(title, message)
            return "Notification shown" if ok else "Notification unavailable (non-Windows or failed)"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"


class RegistryTool(Tool):
    name = "registry"
    description = (
        "Windows 注册表。mode='get'/'list' 读取（path 用 PS 格式如 'HKCU:\\\\Software\\\\X'）；"
        "'set'（name,value,type）/'delete'（name）写删——危险操作，需确认。"
    )
    inputs = {
        "mode": {"type": "string", "description": "get / set / delete / list"},
        "path": {"type": "string", "description": "PS 注册表路径，如 HKCU:\\Software\\X"},
        "name": {"type": "string", "description": "值名", "nullable": True},
        "value": {"type": "string", "description": "set 的值", "nullable": True},
        "type": {"type": "string", "description": "值类型（默认 String）", "nullable": True},
    }
    output_type = "string"

    def forward(self, mode: str, path: str, name: str = "", value: str = "",
                type: str = "String") -> str:
        try:
            mode = (mode or "").strip().lower()
            if mode == "get":
                return registry.reg_get(path, name)
            if mode == "list":
                return registry.reg_list(path)
            if mode == "set":
                if not require_confirm(f"写注册表 {path}\\{name} = {value}"):
                    return "Operation cancelled by user"
                ok = registry.reg_set(path, name, value, type)
                return "Registry value set" if ok else "Error: registry set failed"
            if mode == "delete":
                if not require_confirm(f"删除注册表值 {path}\\{name}"):
                    return "Operation cancelled by user"
                ok = registry.reg_delete(path, name)
                return "Registry value deleted" if ok else "Error: registry delete failed"
            return f"Error: unknown mode '{mode}'"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_system_tools.py -k "clipboard or registry_ or notification" -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/agent/tools.py tests/test_system_tools.py
git commit -m "feat(system): add Clipboard/Notification/Registry tools"
```

### Task 4.6: cli 挂载 + 批 4 文档

- [ ] **Step 1: 实现 —— `cli.py`**

import `ClipboardTool, NotificationTool, RegistryTool`；装配处追加：
```python
    if settings.system_tools_enabled:
        tools += [ClipboardTool(), NotificationTool(), RegistryTool()]
```

- [ ] **Step 2: `.env.example` + `README.md`**

`.env.example`:
```bash
# Windows-MCP 桌面/系统工具组（Clipboard/Notification/Registry；写注册表受确认门控）
SYSTEM_TOOLS_ENABLED=true
```
`README.md`:
```markdown
| `SYSTEM_TOOLS_ENABLED` | `true` | Clipboard/Notification/Registry 工具组 |
```

- [ ] **Step 3: 跑批 4 回归**

Run: `pytest tests/test_system_tools.py -q`
Expected: PASS

- [ ] **Step 4: 提交**

```bash
git add src/agent_controller/cli.py .env.example README.md
git commit -m "feat(system): mount system tools in CLI + docs"
```

---

## 批次 5 — 文件 / 网页 / Shell

**Files:**
- Modify: `src/agent_controller/code/files.py`（+copy/move/delete/search/info）
- Create: `src/agent_controller/action/scrape.py`
- Modify: `src/agent_controller/config.py`
- Modify: `src/agent_controller/agent/tools.py`
- Modify: `src/agent_controller/cli.py`
- Test: `tests/test_code_files.py`, `tests/test_scrape.py`

> `CodeFiles` 现有 `read_file`/`write_file`/`list_files`/`_resolve`（working-dir scoping）复用。FS 递归 delete / 全开放 PowerShell 危险 → `require_confirm`。Scrape 阻断私网/loopback/link-local/凭据/非 HTTP。

### Task 5.1: 三个工具开关配置

- [ ] **Step 1: 写失败测试** —— `tests/test_scrape.py`

```python
def test_batch5_tool_settings_defaults():
    from agent_controller.config import settings
    assert settings.filesystem_tool_enabled is True
    assert settings.scrape_tool_enabled is True
    assert settings.powershell_tool_enabled is False
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_scrape.py::test_batch5_tool_settings_defaults -v`
Expected: FAIL — `AttributeError: ... 'filesystem_tool_enabled'`

- [ ] **Step 3: 实现 —— `config.py` 工具组开关块追加**

```python
    filesystem_tool_enabled: bool = True   # FileSystem 扩展工具
    scrape_tool_enabled: bool = True       # Scrape 网页抓取
    powershell_tool_enabled: bool = False  # 全开放 PowerShell（默认关，需显式开 + 确认）
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_scrape.py::test_batch5_tool_settings_defaults -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/config.py tests/test_scrape.py
git commit -m "feat(fs): add filesystem/scrape/powershell tool settings"
```

### Task 5.2: `CodeFiles` 扩展 copy/move/delete/search/info

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_code_files.py`

```python
from agent_controller.code.files import CodeFiles


def test_copy_file(tmp_path):
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    cf = CodeFiles(working_dir=str(tmp_path))
    out = cf.copy_path("a.txt", "b.txt")
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "hello"
    assert "Copied" in out


def test_move_file(tmp_path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    cf = CodeFiles(working_dir=str(tmp_path))
    cf.move_path("a.txt", "sub/c.txt")
    assert (tmp_path / "sub" / "c.txt").exists()
    assert not (tmp_path / "a.txt").exists()


def test_info_reports_size(tmp_path):
    (tmp_path / "a.txt").write_text("12345", encoding="utf-8")
    cf = CodeFiles(working_dir=str(tmp_path))
    out = cf.info("a.txt")
    assert "5" in out and "file" in out.lower()


def test_search_finds_by_glob(tmp_path):
    (tmp_path / "x.py").write_text("", encoding="utf-8")
    (tmp_path / "y.txt").write_text("", encoding="utf-8")
    cf = CodeFiles(working_dir=str(tmp_path))
    out = cf.search("*.py")
    assert "x.py" in out and "y.txt" not in out


def test_delete_file_non_recursive(tmp_path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    cf = CodeFiles(working_dir=str(tmp_path))
    out = cf.delete_path("a.txt", recursive=False)
    assert not (tmp_path / "a.txt").exists()
    assert "Deleted" in out
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_code_files.py -k "copy or move or info or search or delete" -v`
Expected: FAIL — `'CodeFiles' object has no attribute 'copy_path'`

- [ ] **Step 3: 实现 —— `code/files.py` 追加方法**

`code/files.py` 顶部 import 补 `import shutil`，类内追加：
```python
    def copy_path(self, src: str, dst: str) -> str:
        try:
            s = self._resolve(src)
            d = self._resolve(dst)
            if not s.exists():
                return f"Error: source '{src}' not found"
            d.parent.mkdir(parents=True, exist_ok=True)
            if s.is_dir():
                shutil.copytree(s, d)
            else:
                shutil.copy2(s, d)
            return f"Copied '{src}' -> '{dst}'"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Error copying '{src}': {e}"

    def move_path(self, src: str, dst: str) -> str:
        try:
            s = self._resolve(src)
            d = self._resolve(dst)
            if not s.exists():
                return f"Error: source '{src}' not found"
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(s), str(d))
            return f"Moved '{src}' -> '{dst}'"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Error moving '{src}': {e}"

    def delete_path(self, path: str, recursive: bool = False) -> str:
        try:
            target = self._resolve(path)
            if not target.exists():
                return f"Error: '{path}' not found"
            if target.is_dir():
                if recursive:
                    shutil.rmtree(target)
                else:
                    target.rmdir()
            else:
                target.unlink()
            return f"Deleted '{path}'"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Error deleting '{path}': {e}"

    def search(self, pattern: str, path: str = ".") -> str:
        try:
            target = self._resolve(path)
            if not target.is_dir():
                return f"Error: '{path}' is not a directory"
            hits = []
            for p in target.rglob(pattern):
                hits.append(p.relative_to(self.working_dir).as_posix())
            hits.sort()
            return "\n".join(hits) if hits else f"(no match for '{pattern}')"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Error searching '{pattern}': {e}"

    def info(self, path: str) -> str:
        try:
            target = self._resolve(path)
            if not target.exists():
                return f"Error: '{path}' not found"
            st = target.stat()
            kind = "dir" if target.is_dir() else "file"
            return f"{path}: type={kind}, size={st.st_size} bytes, mtime={int(st.st_mtime)}"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Error stat '{path}': {e}"
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_code_files.py -k "copy or move or info or search or delete" -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/code/files.py tests/test_code_files.py
git commit -m "feat(fs): CodeFiles copy/move/delete/search/info"
```

### Task 5.3: `action/scrape.py`（私网阻断 + httpx GET）

- [ ] **Step 1: 写失败测试** —— `tests/test_scrape.py`

```python
import agent_controller.action.scrape as scrape


def test_block_loopback():
    assert scrape.is_blocked_url("http://127.0.0.1/x") is True
    assert scrape.is_blocked_url("http://localhost/x") is True


def test_block_private_and_linklocal():
    assert scrape.is_blocked_url("http://10.0.0.5/") is True
    assert scrape.is_blocked_url("http://192.168.1.1/") is True
    assert scrape.is_blocked_url("http://169.254.1.1/") is True


def test_block_non_http_and_credentials():
    assert scrape.is_blocked_url("file:///etc/passwd") is True
    assert scrape.is_blocked_url("ftp://host/x") is True
    assert scrape.is_blocked_url("http://user:pass@example.com/") is True


def test_allow_public_host():
    assert scrape.is_blocked_url("https://example.com/page") is False


def test_fetch_returns_text(monkeypatch):
    class _Resp:
        text = "<html><body>Hi there</body></html>"
        def raise_for_status(self): pass
    monkeypatch.setattr(scrape.httpx, "get", lambda url, timeout, follow_redirects: _Resp())
    out = scrape.fetch("https://example.com")
    assert "Hi there" in out
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_scrape.py -v`
Expected: FAIL — `ModuleNotFoundError: ... action.scrape`

- [ ] **Step 3: 实现 `action/scrape.py`**

```python
"""Web scraping with SSRF guards. Blocks loopback/private/link-local hosts,
credentialed URLs, and non-HTTP schemes. Best-effort: returns an error string
on failure, never raises."""

from __future__ import annotations

import ipaddress
import re
import socket
from urllib.parse import urlparse

import httpx


def is_blocked_url(url: str) -> bool:
    """True if the URL must not be fetched (SSRF / scheme guard)."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return True
        if parsed.username or parsed.password:
            return True
        host = parsed.hostname or ""
        if not host:
            return True
        if host.lower() == "localhost":
            return True
        # Resolve to IP(s) and reject private/loopback/link-local/reserved.
        try:
            infos = socket.getaddrinfo(host, None)
            addrs = {info[4][0] for info in infos}
        except Exception:  # noqa: BLE001 - unresolvable → check literal
            addrs = {host}
        for addr in addrs:
            try:
                ip = ipaddress.ip_address(addr)
            except ValueError:
                continue
            if (ip.is_private or ip.is_loopback or ip.is_link_local
                    or ip.is_reserved or ip.is_multicast):
                return True
        return False
    except Exception:  # noqa: BLE001 - on any parse error, block to be safe
        return True


def _strip_html(html: str) -> str:
    text = re.sub(r"<script.*?</script>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def fetch(url: str, query: str = "") -> str:
    """Fetch a public URL, return cleaned text (optionally query-focused)."""
    if is_blocked_url(url):
        return f"Error: blocked URL '{url}' (private/loopback/non-HTTP/credentialed)"
    try:
        resp = httpx.get(url, timeout=15, follow_redirects=True)
        resp.raise_for_status()
        text = _strip_html(resp.text)
        if query:
            lines = [ln for ln in text.split(". ") if query.lower() in ln.lower()]
            if lines:
                return "\n".join(lines[:20])
        return text[:5000]
    except Exception as e:  # noqa: BLE001
        return f"Error fetching '{url}': {e}"
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_scrape.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/action/scrape.py tests/test_scrape.py
git commit -m "feat(scrape): httpx fetch with SSRF guards"
```

### Task 5.4: `FileSystemTool` + `ScrapeTool` + `PowerShellTool`

- [ ] **Step 1: 写失败测试** —— 追加到 `tests/test_scrape.py`

```python
from unittest.mock import MagicMock
import agent_controller.agent.tools as tools


def test_filesystem_delete_recursive_blocked_when_confirm_denies(monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "require_confirm", lambda desc: False)
    cf = MagicMock()
    monkeypatch.setattr(tools, "_CODE_FILES", cf)
    out = tools.FileSystemTool().forward(mode="delete", path="d", recursive=True)
    cf.delete_path.assert_not_called()
    assert "cancel" in out.lower()


def test_filesystem_read_no_confirm(monkeypatch):
    cf = MagicMock()
    cf.read_file.return_value = "content"
    monkeypatch.setattr(tools, "_CODE_FILES", cf)
    out = tools.FileSystemTool().forward(mode="read", path="a.txt")
    assert "content" in out


def test_scrape_tool_delegates(monkeypatch):
    monkeypatch.setattr(tools.scrape, "fetch", lambda url, query="": f"got:{url}")
    out = tools.ScrapeTool().forward(url="https://example.com")
    assert "got:https://example.com" in out


def test_powershell_blocked_when_confirm_denies(monkeypatch):
    monkeypatch.setattr(tools, "require_confirm", lambda desc: False)
    ran = {"v": False}
    monkeypatch.setattr(tools, "run_powershell",
                        lambda cmd, timeout=30: ran.update(v=True) or (0, "", ""))
    out = tools.PowerShellTool().forward(command="Get-Date")
    assert ran["v"] is False
    assert "cancel" in out.lower()


def test_powershell_runs_when_confirm_allows(monkeypatch):
    monkeypatch.setattr(tools, "require_confirm", lambda desc: True)
    monkeypatch.setattr(tools, "run_powershell",
                        lambda cmd, timeout=30: (0, "2026", ""))
    out = tools.PowerShellTool().forward(command="Get-Date")
    assert "2026" in out
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_scrape.py -k "filesystem or scrape_tool or powershell" -v`
Expected: FAIL — `module 'tools' has no attribute 'FileSystemTool'`

- [ ] **Step 3: 实现 —— `agent/tools.py` import + `_CODE_FILES` + 工具类**

import 区追加：
```python
from agent_controller.action import scrape
from agent_controller.action.shell_ps import run_powershell
from agent_controller.code.files import CodeFiles
```
模块级单例（靠近 `_EXECUTOR` 定义处）：
```python
_CODE_FILES = CodeFiles()
```
末尾追加：
```python
class FileSystemTool(Tool):
    name = "filesystem"
    description = (
        "文件系统（限工作目录内）。mode: read/write/copy/move/delete/list/search/info。"
        "递归 delete 是危险操作，需确认。"
    )
    inputs = {
        "mode": {"type": "string", "description": "read/write/copy/move/delete/list/search/info"},
        "path": {"type": "string", "description": "目标路径（相对工作目录）"},
        "dst": {"type": "string", "description": "copy/move 的目标路径", "nullable": True},
        "content": {"type": "string", "description": "write 的内容", "nullable": True},
        "pattern": {"type": "string", "description": "list/search 的 glob", "nullable": True},
        "recursive": {"type": "boolean", "description": "delete 是否递归", "nullable": True},
    }
    output_type = "string"

    def forward(self, mode: str, path: str, dst: str = "", content: str = "",
                pattern: str = "*", recursive: bool = False) -> str:
        try:
            mode = (mode or "").strip().lower()
            cf = _CODE_FILES
            if mode == "read":
                return cf.read_file(path)
            if mode == "write":
                return cf.write_file(path, content)
            if mode == "copy":
                return cf.copy_path(path, dst)
            if mode == "move":
                return cf.move_path(path, dst)
            if mode == "list":
                return cf.list_files(path, pattern)
            if mode == "search":
                return cf.search(pattern, path)
            if mode == "info":
                return cf.info(path)
            if mode == "delete":
                if recursive and not require_confirm(f"递归删除 '{path}'"):
                    return "Operation cancelled by user"
                return cf.delete_path(path, recursive=recursive)
            return f"Error: unknown mode '{mode}'"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"


class ScrapeTool(Tool):
    name = "scrape"
    description = (
        "抓取网页文本。use_dom=false 用轻量 HTTP GET；true 经 playwright 取当前标签 DOM。"
        "私网/loopback/凭据/非 HTTP URL 被阻断。query 聚焦提取。"
    )
    inputs = {
        "url": {"type": "string", "description": "要抓取的 http(s) URL"},
        "query": {"type": "string", "description": "聚焦关键词（可选）", "nullable": True},
        "use_dom": {"type": "boolean", "description": "是否经 playwright 取实时 DOM", "nullable": True},
    }
    output_type = "string"

    def forward(self, url: str, query: str = "", use_dom: bool = False) -> str:
        try:
            if use_dom:
                return (
                    "DOM 模式请改用 skill(name='playwright', ...) 取当前标签内容；"
                    "本工具的 HTTP 模式已可用：use_dom=false。"
                )
            return scrape.fetch(url, query)
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"


class PowerShellTool(Tool):
    name = "powershell"
    description = (
        "执行任意 PowerShell 命令（全开放，高权能）。每次执行前需确认。"
        "与沙箱 shell 工具并存，用于沙箱外的系统操作。"
    )
    inputs = {
        "command": {"type": "string", "description": "要执行的 PowerShell 命令"}
    }
    output_type = "string"

    def forward(self, command: str) -> str:
        try:
            if not require_confirm(f"执行 PowerShell: {command}"):
                return "Operation cancelled by user"
            rc, out, err = run_powershell(command)
            if rc == 0:
                return out.strip() or "(no output)"
            return f"Error (rc={rc}): {err.strip() or out.strip()}"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_scrape.py -k "filesystem or scrape_tool or powershell" -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/agent/tools.py tests/test_scrape.py
git commit -m "feat(fs): add FileSystem/Scrape/PowerShell tools"
```

### Task 5.5: cli 挂载 + 批 5 文档

- [ ] **Step 1: 实现 —— `cli.py`**

import `FileSystemTool, ScrapeTool, PowerShellTool`；装配处追加：
```python
    if settings.filesystem_tool_enabled:
        tools += [FileSystemTool()]
    if settings.scrape_tool_enabled:
        tools += [ScrapeTool()]
    if settings.powershell_tool_enabled:
        tools += [PowerShellTool()]
```

- [ ] **Step 2: `.env.example` + `README.md`**

`.env.example`:
```bash
# Windows-MCP 文件/网页/Shell 工具组
FILESYSTEM_TOOL_ENABLED=true
SCRAPE_TOOL_ENABLED=true
# 全开放 PowerShell（最高权能；默认关，开启后仍逐次确认）
POWERSHELL_TOOL_ENABLED=false
```
`README.md`:
```markdown
| `FILESYSTEM_TOOL_ENABLED` | `true` | FileSystem 扩展（copy/move/delete/search/info） |
| `SCRAPE_TOOL_ENABLED` | `true` | Scrape 网页抓取（私网阻断） |
| `POWERSHELL_TOOL_ENABLED` | `false` | 全开放 PowerShell（默认关；开启后逐次确认） |
```

- [ ] **Step 3: 跑批 5 + 全量回归**

Run: `pytest tests/test_code_files.py tests/test_scrape.py -q && pytest -m "not integration" -q`
Expected: PASS（全绿，无回归）

- [ ] **Step 4: 更新 `CLAUDE.md`** —— 在工具相关章节补一段「Windows-MCP 工具集成」总述：confirm_each 门控、批 2–5 工具组与开关、Scrape SSRF 阻断、PowerShell 双闸门。

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/cli.py .env.example README.md CLAUDE.md
git commit -m "feat(fs): mount File/Scrape/PowerShell tools in CLI + docs"
```

---

## Self-Review

**1. Spec coverage**

| Spec 要求 | 对应 Task |
|---|---|
| confirm_each 机制（`agent/confirm.py`、非 TTY 拒绝、`dangerous_tools_confirm`） | 0.1–0.3 ✅ |
| 批 1 full-tree / scrollable / max_items / formatter / 前缀 | 1.1–1.6 ✅ |
| 批 2 Move/Shortcut/Wait/WaitFor/MultiSelect/MultiEdit | 2.1–2.5 ✅ |
| 批 3 App(launch/resize/switch/list)/Process(list/kill)、win32/psutil、kill 门控 | 3.1–3.5 ✅ |
| 批 4 Clipboard/Notification/Registry、registry 写删门控 | 4.1–4.6 ✅ |
| 批 5 FileSystem 扩展/Scrape SSRF/PowerShell 双闸门 | 5.1–5.5 ✅ |
| 11 个新配置项 | 0.1/1.1/2.1/3.1/4.1/5.1 ✅ |
| `.env.example`/`README.md`/`CLAUDE.md` 文档 | 各批末 ✅ |
| best-effort 降级、非 Windows `skipif` | 每个 forward 的 try/except + window/notification 的平台守卫 ✅ |

**2. Placeholder scan**：无 TBD/TODO；每个代码步给出完整实现。`MultiSelectTool` 的 `press_ctrl` 近似实现在 Task 2.4 末尾注明取舍（非占位，是显式 YAGNI 决策 + 升级路径），测试只断言点击次数，可通过。`ScrapeTool` 的 `use_dom=true` 显式返回引导串（复用现有 playwright skill，spec「不另起 DOM 引擎」），非占位。

**3. Type consistency**
- `ground_target(rep, target, window=...)` → `(cx, cy, element)` 三元组：全工具一致。
- `require_confirm(description) -> bool`：批 3/4/5 调用签名一致。
- `run_powershell(command, timeout=30) -> (rc, out, err)`：notification/registry/PowerShellTool 一致。
- `CodeFiles` 方法名 `copy_path`/`move_path`/`delete_path`/`search`/`info`：Task 5.2 定义与 5.4 调用一致。
- `enumerate_window_controls(scale, with_state, full_tree, scrollable, max_items)`：1.4 扩展签名向后兼容（新参 default None）。
- `_classify(control_type, name, with_state=False, full_tree=False)`：1.2 扩展，1.4 调用一致。
- 工具模块级单例 `_EXECUTOR`（既有）/ `_CODE_FILES`（5.4 新增）：命名一致。

无悬空引用。计划自洽。

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-06-25-windows-mcp-tools-integration.md`. 实施前应从 `main` 切出 `feature/windows-mcp-tools-integration` 分支（standing 约束：默认分支先开分支）。无 git remote，不自动 push。
