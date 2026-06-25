# Windows-MCP 工具能力集成 — 设计 Spec

**日期:** 2026-06-25
**状态:** 待用户审阅
**参考:** [CursorTouch/Windows-MCP](https://github.com/CursorTouch/Windows-MCP)(纯 UIA-tree 的 Windows Computer-Use MCP server,18 个工具)

## Goal

参考 Windows-MCP,把它的全部可靠工具能力以**原生工具**形式重写融入 Agent-Controller,补齐我们在「主动等待、窗口/进程管理、桌面/系统工具、完整 UIA 树感知 + 可滚动区域」上的空白,同时保留我们独有的 OCR+视觉感知、分层规划、经验记忆、grounding 路由等智能层。方向是**用它的「工具广度」补我们的「智能深度」**,不是替换。

## 决策摘要(brainstorming 已锁定)

| 维度 | 决策 |
|---|---|
| 集成形态 | **A. 原生工具**——用我们的风格重写,融入现有 `executor`/`perception`/`action`,复用 DPI scaling、grounding、轨迹记录、规划层。**不**挂 Windows-MCP 外部进程。 |
| 范围 | **全部纳入**——①直接缺 + ②已有基建待暴露 + ③已有等价/边缘(Registry、FileSystem 扩展、Scrape、全开放 PowerShell)。 |
| 危险工具门控 | **confirm_each**——全开放 PowerShell、Registry 写/删、FileSystem 递归删默认**可用但逐次确认**。 |
| UIA 感知融入 | **C. Hybrid 增强**——扩展现有 `uia_controls` 注入接缝产出完整 UIA 树 + 可滚动区域,与视觉/OCR 元素走现有 dedup 融合;配开关可关视觉/OCR 逼近纯 UIA 速度。 |

## 架构

所有新工具遵循现有工具模式(参照 `agent/tools.py::ClickTool`):

- 继承 smolagents `Tool`,定义 `name`/`description`/`inputs`/`output_type`/`forward`。
- 动作类工具持有模块级 `_EXECUTOR`(`ActionExecutor`),目标解析走 `ground_target(rep, target, window)`,坐标动作复用 DPI scaling。
- **best-effort**:任何失败降级为返回字符串(`"Error: ..."`/`"could not ..."`),绝不抛异常、绝不破坏主任务;非 Windows / import 失败的能力静默降级。
- 成功动作经 `_record_step(TrajectoryStep(...))` 记入轨迹(沿用现有字段,必要时新增可选字段)。
- 在 `cli.py` 的工具装配处按 `settings.*_enabled` 开关挂载。

数据流不变:`perception → representation → (LLM) → action`。感知增强落在 perception 层,其余新工具落在 action/agent 层。

### confirm_each 门控机制(新增,横切)

新增 `agent/confirm.py`:

```python
ConfirmFn = Callable[[str], bool]   # 入参:将执行操作的人类可读描述;返回是否放行

def default_confirmer(description: str) -> bool:
    """CLI 交互确认。非 TTY 环境(MCP host / 自动化)默认拒绝并提示用 env 放行。"""
    ...

# 经 ContextVar 暴露,测试可注入 mock;CLI 启动时设为 default_confirmer
_confirmer: ContextVar[ConfirmFn]

def require_confirm(description: str) -> bool:
    """危险工具执行前调用。settings.dangerous_tools_confirm=False 时直接放行(信任环境)。"""
```

- 危险工具在执行破坏性操作**前**调用 `require_confirm("将执行: <具体命令/路径>")`;返回 False 则不执行、返回 `"Operation cancelled by user"`。
- `settings.dangerous_tools_confirm`(默认 `true`)= confirm_each;设 `false` 即全放行(信任环境)。
- 非交互环境(`not sys.stdin.isatty()`)下 `default_confirmer` 默认拒绝,提示设 `DANGEROUS_TOOLS_CONFIRM=false` 放行——避免 MCP host/CI 里挂起等待输入。

## 工具清单与分批

每批可独立测试 + 提交。批内工具同构,照 `ClickTool` 模式批量加。

### 批次 1 — 感知增强:完整 UIA 树 + 可滚动区域

**文件:** `perception/uia_controls.py`(扩展)、`representation/formatter.py`(渲染)、`config.py`、`perception/__init__.py`(接线已存在,无需改)。

- `enumerate_window_controls(...)` 在现有「精简 3 控件 / 状态注入」之上,增加两个**独立开关**的增强:
  - `perception_uia_full_tree`(默认 `false`):遍历前台窗口 UIA 树,把所有可交互控件(Button/Edit/CheckBox/RadioButton/ComboBox/MenuItem/ListItem/TabItem/Hyperlink/TreeItem 等)作为 `UIElement` 注入。沿用现有 `_iter_nodes`/`_classify`/`_rect_to_bbox`/`_read_state`;list/tree **items 默认仍排除**(可被 `perception_uia_max_items` 上限放开,防 markup 爆炸)。
  - `perception_uia_scrollable`(默认 `true`):对支持 ScrollPattern 且 `HorizontallyScrollable`/`VerticallyScrollable` 为真的容器,产出一个 `UIElement`,`element_type="scrollable"`,`state` 复用现有 `_scroll_state`(如 `v=62%`)。
- `representation/formatter.py`:`scrollable` 类型渲染为 `[scroll_1] scrollable "<容器名>" [v=62%] at (...)`,使 LLM 知道哪些区域可滚 + 当前位置。`ElementRegistry` 给 `scroll_*` 前缀(扩 `representation/registry.py` 前缀表)。
- **逼近纯 UIA**:文档说明 + 便捷——`perception_uia_full_tree=true` 且 `detector_backend=mock`(零视觉)+ `ocr_backend` 关,即得 Windows-MCP 式的纯 UIA 快速感知;默认 hybrid(视觉/OCR + UIA 融合)精度最高。融合走现有 `deduplicate_elements`(UIA 元素 confidence `0.99` 赢 dedup tie,已是现状)。

**测试**(`tests/test_perception_uia_controls.py` 扩展,Windows-only skip):注入 fake UIA 树节点,断言 full-tree 模式产出预期可交互元素、scrollable 容器产出 `scroll_*` 元素 + state;非 Windows 返回 `[]`;`perception_uia_max_items` 上限生效。formatter 测试断言 `[scroll_*]` 渲染。

### 批次 2 — 输入工具补全

**文件:** `agent/tools.py`(新增工具类)、`cli.py`(挂载)、`config.py`。

| 工具 | inputs | 底层 | 说明 |
|---|---|---|---|
| `move` `MoveTool` | `target` | `executor.move_to`(经 `ground_target` 解析坐标) | 仅移动指针(hover) |
| `shortcut` `ShortcutTool` | `keys`(如 `"ctrl+c"`) | `executor.hotkey(keys.split("+"))` | 解析 `+` 组合键 |
| `wait` `WaitTool` | `seconds`(float) | `executor.wait` | 固定延时 |
| `wait_for` `WaitForTool` | `kind`(`text`/`window`/`element`/`focus`)、`value`、`timeout`(默认 10)、`interval`(默认 0.5) | 轮询 `get_screen_representation()` / `get_active_window()` 直到命中或超时 | 主动等待;命中返回命中信息,超时返回 `"timeout: <value> not found in Ns"` |
| `multi_select` `MultiSelectTool` | `targets`(list)、`press_ctrl`(默认 false) | 逐个 `ground_target`+`executor.click`,`press_ctrl` 时按住 Ctrl | 批量选择/多点击 |
| `multi_edit` `MultiEditTool` | `edits`(list of `[target, text]`) | 逐对 `ground_target`+`type_text` | 批量填表 |

- `WaitForTool` 是补「只有被动 verify」空白的核心:`kind="text"` 在 markup 里找子串;`window` 比对活动窗口标题;`element` 用 `ground_target` 能否解析;`focus` 读 UIA 焦点元素(Windows-only,降级为 element)。全程 best-effort,超时不报错只返回提示。
- 批量工具复用单个工具的 `ground_target`+verify+`_record_step` 路径,逐项记步。

**测试**(`tests/test_agent_tools.py` 扩展 / 新 `tests/test_input_tools.py`):mock `_EXECUTOR` 与 `get_screen_representation`;断言 `shortcut` 拆键正确、`wait_for` 命中即返回 / 超时返回 timeout 串、`multi_*` 逐项调用。无真实屏幕。

### 批次 3 — 窗口与进程管理

**文件:** `action/window.py`(新增,win32)、`action/process.py`(新增,psutil)、`agent/tools.py`、`config.py`、`pyproject.toml`(+`psutil`)。

- `AppTool`(`name="app"`,`mode` ∈ `launch`/`resize`/`switch`/`list`):
  - `launch` → 复用 `executor.launch_app`;
  - `switch`(`name`)→ `win32gui.EnumWindows` 找标题匹配 + `SetForegroundWindow`;
  - `resize`(`name?`、`x,y,w,h`)→ `MoveWindow`(省略 name 用活动窗口);
  - `list` → 枚举可见顶层窗口标题 + 句柄。
  - 复用 `perception/window.py` 已有的 win32 基建。`LaunchAppTool` 保留(向后兼容),`AppTool` 是其超集。
- `ProcessTool`(`name="process"`,`mode` ∈ `list`/`kill`):
  - `list`(`filter?`、`sort_by?`)→ `psutil.process_iter`(name/pid/cpu/mem);
  - `kill`(`pid` 或 `name`)→ `psutil` 终止。**kill 是危险操作 → `require_confirm`**。
- 非 Windows:`AppTool` 的窗口管理降级提示;`ProcessTool` 用 psutil 跨平台可用。

**测试:** mock win32 / psutil;断言 `switch`/`resize`/`list` 调用正确、`process kill` 在 confirm=False 时不执行。Windows-only 部分 skip。

### 批次 4 — 桌面/系统工具

**文件:** `agent/tools.py`、`action/notification.py`(新增)、`action/registry.py`(新增)、`config.py`。

- `ClipboardTool`(`name="clipboard"`,`mode` ∈ `get`/`set`,`text?`)→ `executor.get_clipboard`/`set_clipboard`(基建已存在)。
- `NotificationTool`(`name="notification"`,`title`、`message`)→ Windows toast。**实现走 PowerShell `BurntToast` 不可保证安装 → 改用 `win32` 的 `Shell_NotifyIcon` 气泡,或最简经 PowerShell `[Windows.UI.Notifications]`**;失败降级为 no-op + 提示。无新强依赖。
- `RegistryTool`(`name="registry"`,`mode` ∈ `get`/`set`/`delete`/`list`,`path`、`name?`、`value?`、`type?`)→ 底层走 PowerShell(`Get-ItemProperty`/`Set-ItemProperty`/`Remove-Item`/`Get-ChildItem`),路径用 PS 格式(`HKCU:\...`)。**set/delete 是危险操作 → `require_confirm`**。

**测试:** mock executor / PowerShell 执行器;断言 `clipboard get/set`、`registry get/list` 读路径正确、`registry set/delete` 在 confirm=False 时取消。

### 批次 5 — 文件 / 网页 / Shell

**文件:** `code/files.py`(扩展)、`agent/tools.py`、`action/scrape.py`(新增)、`config.py`。

- `FileSystemTool`(`name="filesystem"`,`mode` ∈ `read`/`write`/`copy`/`move`/`delete`/`list`/`search`/`info`):
  - `read`/`write` 复用现有 `code/files.py`(scoped 到 `CODE_WORKING_DIR`);
  - 新增 `copy`/`move`/`list`/`search`(glob)/`info`(size/mtime/type);
  - **`delete` 递归删是危险操作 → `require_confirm`**;
  - 沿用现有 working-dir scoping。
- `ScrapeTool`(`name="scrape"`,`url`、`query?`、`use_dom`(默认 false))→ `use_dom=false` 用 `httpx` 轻量 GET + 文本清洗;`use_dom=true` 经现有 `playwright` skill 取活动标签 DOM。**安全:阻断私网/loopback/link-local/凭据 URL/非 HTTP scheme**(照 Windows-MCP)。`query` 聚焦提取。
- `PowerShellTool`(`name="powershell"`,`command`)→ 全开放 PowerShell 执行(与现有沙箱 `ShellTool` 并存,后者保留)。**整工具危险 → `require_confirm` 每次执行**。

**测试:** `tests/test_code_files.py` 扩展(copy/move/list/search/info + delete confirm);`scrape` mock httpx 断言私网阻断;`powershell` mock 执行器断言 confirm 门控。

## 配置项(新增 `agent_controller.config.settings` + `.env.example` + `README.md`)

| Knob | 类型 | 默认 | 含义 |
|---|---|---|---|
| `perception_uia_full_tree` | bool | `false` | 注入完整 UIA 可交互树(默认仅精简补漏) |
| `perception_uia_scrollable` | bool | `true` | 注入可滚动区域 + 滚动位置 |
| `perception_uia_max_items` | int | `0` | list/tree items 注入上限(0=不注入 items) |
| `dangerous_tools_confirm` | bool | `true` | 危险工具逐次确认;`false`=信任环境全放行 |
| `window_tools_enabled` | bool | `true` | App/Process 工具开关 |
| `system_tools_enabled` | bool | `true` | Clipboard/Notification/Registry 工具开关 |
| `filesystem_tool_enabled` | bool | `true` | FileSystem 扩展工具开关 |
| `scrape_tool_enabled` | bool | `true` | Scrape 工具开关 |
| `powershell_tool_enabled` | bool | `false` | 全开放 PowerShell 工具开关(默认关,需显式开) |
| `input_tools_enabled` | bool | `true` | Move/Shortcut/Wait/WaitFor/Multi* 工具开关 |

> 注:全开放 PowerShell 即使门控 confirm_each,仍**默认关**(`powershell_tool_enabled=false`),因为它是最高权能;用户须显式开启 + 逐次确认双重闸门。其余危险动作(Registry 写删、FS 递归删、Process kill)随其工具组默认开,靠 `dangerous_tools_confirm` 逐次确认兜底。

## 错误处理(best-effort 链)

- 所有新工具:解析失败 → `"Error: could not resolve ..."`;执行异常 → 捕获返回 `"Error: <e>"`;不抛、不破坏主任务。
- confirm 拒绝 → `"Operation cancelled by user"`,不执行。
- UIA / win32 在非 Windows 或 import 失败 → 感知增强返回 `[]`,工具返回降级提示。
- Scrape 命中私网/坏 scheme → 拒绝 + 原因。
- 净不变量:**新增能力绝不让既有任务跑不起来**;关掉所有新开关 = 今日行为逐字节不变。

## 测试策略

- 全部单测注入 fake executor / fake UIA 节点 / mock PowerShell·httpx·win32·psutil,**无真实屏幕、无真实模型、无真实注册表写入**。
- confirm 机制:测试注入 mock confirmer(True/False 两路),断言 False 路不触达底层副作用。
- Windows-only 工具(UIA full-tree、窗口管理、Registry、Notification)在非 Windows `skipif`。
- 命令:
  ```bash
  pytest tests/test_perception_uia_controls.py tests/test_representation.py -q   # 批1
  pytest tests/test_input_tools.py tests/test_agent_tools.py -q                  # 批2
  pytest tests/test_window_process.py -q                                         # 批3
  pytest tests/test_system_tools.py -q                                           # 批4
  pytest tests/test_code_files.py tests/test_scrape.py -q                        # 批5
  pytest -m "not integration" -q                                                 # 全回归
  ```

## 复用的现有代码

- `ActionExecutor`(`move_to`/`hotkey`/`wait`/`get_clipboard`/`set_clipboard`/`launch_app` 已就绪)。
- `ground_target` + `ScreenRepresentation.resolve` 目标解析;`_capture_or_none`/`describe_change`/`classify_change`/`_record_step`/`_note_recovery` verify+记轨迹助手。
- `perception/uia_controls.py` 的 `_iter_nodes`/`_classify`/`_rect_to_bbox`/`_read_state`/`_scroll_state`(批1 直接复用)。
- `perception/window.py` win32 基建(批3)。
- `code/files.py` working-dir scoping(批5)。
- `playwright` skill(批5 Scrape DOM 模式)。
- best-effort / gated 降级与 `_record_step` 无 recorder 时 no-op 的既有约定。

## 风险与缓解

| 风险 | 缓解 |
|---|---|
| 全 UIA 树注入导致 markup 爆炸 | items 默认排除,`perception_uia_max_items` 上限;默认 full-tree 关。 |
| 危险工具误操作(删文件/改注册表/杀进程) | confirm_each 逐次确认;非交互环境默认拒绝;PowerShell 双闸门(默认关+确认)。 |
| 新依赖(psutil)增重 | 仅 psutil 一个轻依赖入 `pyproject.toml`;通知/注册表走 PowerShell 不新增依赖。 |
| 非 Windows 退化 | 全部 Windows-only 能力 import 失败/平台不符即降级 `[]`/提示,跨平台工具(psutil/httpx/clipboard)照常。 |
| 范围过大、一次难评审 | 单一总 spec,**writing-plans 按 5 批出 task**,每批独立测试 + 提交,可分次落地。 |

## 范围说明(YAGNI)

- **不**挂 Windows-MCP 外部进程、**不**引入 uv/uvx、**不**复制其遥测/OAuth/watchdog/注册表 host 等 server 基建——只取「工具能力」。
- 浏览器 DOM 抓取复用现有 `playwright` skill,不另起 DOM 引擎。
- `Type`/`Click`/`Scroll`/`Drag`/`LongPress` 已有,不重做。
- 沙箱 `ShellTool`/`Read|WriteFileTool` 保留;新工具是其超集补充,不删旧。
