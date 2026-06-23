# Playwright & UIA 内置 MCP Skill 设计文档

> **主题**：为 Agent-Controller 增加 Playwright 浏览器自动化 skill 与 Windows UI Automation（UIA）无障碍控件树自动化 skill，两者均以内置 MCP server 进程形式运行；同时让 Agent-Controller 自身可被外部 MCP client 调用。
> **日期**：2026-06-23
> **版本**：v1.0
> **状态**：已确认设计，待写实现计划
> **范围**：新增 `mcp/` 子包、两个内置 MCP server、两个内置 skills、对外 MCP host；不改变现有 perception/action/agent 核心逻辑。

---

## 1. 目标与定位

在已有桌面自动化（OCR + 视觉检测 + 鼠标键盘）与代码能力基础上，再增加两类专门的自动化能力：

- **Playwright skill**：驱动 Chromium/Firefox/WebKit 浏览器，适合 Web 页面、后台管理、在线表单等场景。
- **UIA skill**：通过 Windows UI Automation 无障碍树驱动原生桌面应用（Win32 / WinForms / WPF / UWP），适合老 ERP、SAP GUI、SCADA 等无 API 软件。

两者都作为**内置 MCP server**运行，Agent-Controller 作为 **MCP client** 通过 stdio 长连接调用。同时 Agent-Controller 整体也能作为 **MCP server** 对外暴露自己的工具（screenshot/click/code/skill 等）。

延续现有原则：
- **顾问优先、LLM 主导**：skill 只提供能力，决策在 LLM。
- **进程隔离**：Playwright / UIA 各自独立子进程，崩溃不影响主 agent。
- **best-effort**：MCP 连接失败时 skill 返回友好降级信息。
- **记忆兼容**：skill 调用步骤进入 `TrajectoryRecorder`。

---

## 2. 参考项目

| 项目 | 参考价值 |
|---|---|
| [VikashLoomba/MCP-Server-Playwright](https://github.com/VikashLoomba/MCP-Server-Playwright) | MCP Playwright server 工具设计：browser_navigate、browser_screenshot、browser_click、browser_fill、browser_evaluate 等。 |
| [SuperMarioYL/uia-agent](https://github.com/SuperMarioYL/uia-agent) | UIA 树驱动 agent 的范式：dump 剪枝后的 UIA 树 → LLM 输出结构化 Action → Invoke/Value/SelectionItem/ExpandCollapse 模式分发。 |
| [modelcontextprotocol/python-sdk](https://github.com/modelcontextprotocol/python-sdk) | 官方 Python MCP SDK，提供 `Server`、`ClientSession`、`stdio_client`、`stdio_server` 等。 |

---

## 3. 架构与文件结构

```
src/agent_controller/
├── mcp/                                    # MCP 基础设施（新）
│   ├── __init__.py
│   ├── servers/                            # 内置 MCP server 入口
│   │   ├── __init__.py
│   │   ├── playwright_server.py            # Playwright MCP server
│   │   └── uia_server.py                   # UIA MCP server
│   ├── host.py                             # 对外暴露 Agent-Controller 为 MCP server
│   ├── client.py                           # stdio MCP client 封装
│   └── manager.py                          # 内置 server 生命周期管理
├── skills/
│   └── builtin/
│       ├── playwright_skill.py             # 调用 Playwright MCP server
│       └── uia_skill.py                    # 调用 UIA MCP server
├── agent/
│   └── tools.py                            # SkillTool 已存在，无需新增
├── cli.py                                  # 启动/停止 MCP manager
└── config.py                               # 新增 mcp_* 配置

# 对外 MCP host 入口
.claude/skills/agent_controller/main.py     # 已存在，可复用
scripts/mcp_host.py                         # 独立启动 MCP host（新增）
```

### 3.1 与既有架构的关系

- 不改动 perception / representation / action 层。
- `memory/` 和 `recovery/` 继续生效；skill 调用通过 `_record_step` 记录。
- `SkillTool` 已存在，新增 skills 只需注册到 registry。
- CLI 启动 agent 时同时启动 `McpManager`；任务结束后统一关闭。

---

## 4. 依赖

`pyproject.toml` 新增核心依赖：

```toml
dependencies = [
    ...
    "mcp>=1.0.0",           # 官方 MCP Python SDK
    "playwright>=1.40.0",   # 浏览器自动化
    "uiautomation>=2.0.20", # Windows UI Automation（纯 Python，Windows only）
]
```

Playwright 浏览器二进制由 `playwright install` 单独安装，不随 pip 自动下载。首次使用需提示用户运行。

---

## 5. MCP 基础设施

### 5.1 `mcp/manager.py` — 内置 server 生命周期

```python
class McpManager:
    """Start, keep alive, and stop built-in MCP servers."""

    def __init__(self):
        self._servers: Dict[str, McpClient] = {}

    async def start(self):
        # 启动 Playwright server
        self._servers["playwright"] = await self._start_server(
            "playwright",
            [sys.executable, "-m", "agent_controller.mcp.servers.playwright_server"],
        )
        # 启动 UIA server（仅 Windows）
        if sys.platform == "win32":
            self._servers["uia"] = await self._start_server(
                "uia",
                [sys.executable, "-m", "agent_controller.mcp.servers.uia_server"],
            )

    async def _start_server(self, name: str, cmd: List[str]) -> McpClient:
        client = McpClient(name)
        await client.connect(cmd)
        return client

    async def get_client(self, name: str) -> Optional[McpClient]:
        return self._servers.get(name)

    async def stop(self):
        for client in self._servers.values():
            await client.close()
```

Manager 在 `run_task` 启动时初始化，在 finally 中关闭。若某 server 启动失败，该 skill 返回「server 未启动」而不拖垮主任务。

### 5.2 `mcp/client.py` — stdio MCP client

```python
class McpClient:
    """Thin wrapper around mcp SDK stdio_client + ClientSession."""

    def __init__(self, name: str):
        self.name = name
        self.session: Optional[ClientSession] = None
        self._streams = None

    async def connect(self, cmd: List[str]):
        self._streams = await self._exit_stack.enter_async_context(stdio_client(ServerParameters(command=cmd[0], args=cmd[1:])))
        read, write = self._streams
        self.session = await self._exit_stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()

    async def call_tool(self, tool_name: str, args: dict) -> dict:
        if self.session is None:
            raise RuntimeError(f"MCP server '{self.name}' not connected")
        result = await self.session.call_tool(tool_name, args)
        return {"content": [c.model_dump() for c in result.content], "isError": result.isError}

    async def list_tools(self) -> List[dict]:
        tools = await self.session.list_tools()
        return [t.model_dump() for t in tools.tools]

    async def close(self): ...
```

### 5.3 `mcp/host.py` — 对外暴露 Agent-Controller 为 MCP server

```python
async def serve_agent_controller_mcp():
    """Expose Agent-Controller tools as an MCP server via stdio."""
    server = Server("agent-controller")

    @server.list_tools()
    async def list_tools() -> List[Tool]:
        return [
            Tool(name="screenshot", description="...", inputSchema={...}),
            Tool(name="click", ...),
            Tool(name="code", ...),
            Tool(name="skill", ...),
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict):
        # route to the corresponding tool in agent/tools.py
        ...

    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())
```

Host 可以通过 `python -m agent_controller.mcp.host` 独立启动，也可以被 Claude Desktop 配置为 MCP server：

```json
{
  "mcpServers": {
    "agent-controller": {
      "command": "python",
      "args": ["-m", "agent_controller.mcp.host"]
    }
  }
}
```

---

## 6. Playwright MCP Server

`mcp/servers/playwright_server.py` 是一个独立进程，启动后通过 stdio 接收 MCP 请求。

### 6.1 工具列表

| 工具 | 输入 | 输出 |
|---|---|---|
| `browser_launch` | `browser_type`: chromium/firefox/webkit, `headless`: bool, `url`: str | 启动浏览器并导航 |
| `browser_navigate` | `url`: str | 页面导航 |
| `browser_screenshot` | `selector`: str?, `full_page`: bool? | PNG base64 或保存路径 |
| `browser_click` | `selector`: str | 点击元素 |
| `browser_click_text` | `text`: str | 按文本点击 |
| `browser_fill` | `selector`: str, `value`: str | 填充输入框 |
| `browser_type` | `selector`: str, `text`: str | 模拟键盘输入 |
| `browser_select` | `selector`: str, `value`: str | 选择 option |
| `browser_evaluate` | `script`: str | 执行 JS，返回结果 |
| `browser_get_text` | `selector`: str? | 获取元素文本或页面文本 |
| `browser_close` | — | 关闭浏览器 |

### 6.2 实现要点

- 使用 `async_playwright` 管理 browser/context/page。
- 单 server 实例只维护一个 browser + 一个 context + 一个 page（简化状态）。
- 所有工具调用返回 text/image 内容；image 用 MCP `ImageContent`。
- 崩溃或调用 `browser_close` 后，可重新 `browser_launch`。

---

## 7. UIA MCP Server

`mcp/servers/uia_server.py` 是 Windows-only 的独立进程。

### 7.1 工具列表

| 工具 | 输入 | 输出 |
|---|---|---|
| `uia_dump_tree` | `app_name`: str?, `max_depth`: int? | 剪枝后的 UIA 树文本/JSON |
| `uia_click` | `element_id`: str | Invoke 模式点击 |
| `uia_type` | `element_id`: str, `text`: str | Value 模式输入文本 |
| `uia_get_value` | `element_id`: str | 获取 Value |
| `uia_set_value` | `element_id`: str, `value`: str | 设置 Value |
| `uia_select` | `element_id`: str | SelectionItem 选择 |
| `uia_expand` | `element_id`: str | ExpandCollapse 展开/折叠 |
| `uia_scroll` | `element_id`: str, `direction`: up/down | Scroll 模式滚动 |
| `uia_send_keys` | `keys`: str | 发送快捷键（如 `^s`） |

### 7.2 实现要点

- 基于 `uiautomation` 库（yinkaisheng/Python-UIAutomation-for-Windows）。
- `uia_dump_tree` 抓取当前焦点窗口或指定进程名的 UIA 树，剪枝：
  - 最大深度默认 12。
  - 节点数默认 ≤400。
  - 丢弃 `IsOffscreen=True`、无 Name、无可用 Pattern 的叶子。
  - 每个节点生成稳定 hash ID（如 `sha1(name+class+automation_id+bounding_rect)[:12]`）。
- 动作分发使用真实 UIA Pattern：
  - 点击 → `GetInvokePattern().Invoke()`
  - 输入 → `GetValuePattern().SetValue(text)`
  - 选择 → `GetSelectionItemPattern().Select()`
  - 展开 → `GetExpandCollapsePattern().Expand()`
- 非 Windows 平台 server 启动即返回错误：工具调用返回 `isError=True`。

---

## 8. Skills 封装

### 8.1 `skills/builtin/playwright_skill.py`

```python
class PlaywrightSkill(Skill):
    name = "playwright"
    description = "Drive a web browser via Playwright MCP server"
    parameters = {...}

    def run(self, args: dict) -> SkillResult:
        client = get_mcp_manager().get_client("playwright")
        if client is None:
            return SkillResult(success=False, output="Playwright MCP server not available")
        # args 里包含 tool / tool_args，直接透传给 MCP server
        result = asyncio.run(client.call_tool(args["tool"], args.get("tool_args", {})))
        return SkillResult(success=not result.get("isError"), output=format_result(result))
```

为了让 LLM 更容易使用，skill 描述里列出可用工具名称和示例。

### 8.2 `skills/builtin/uia_skill.py`

结构与 PlaywrightSkill 类似，target client 为 `"uia"`。

### 8.3 `INSTRUCTIONS` 更新

在 `cli.py` 的 `INSTRUCTIONS` 中补充：

```
- 浏览器任务：调用 skill(name="playwright", args={"tool": "browser_navigate", "tool_args": {"url": "..."}})
- Windows 原生应用任务：调用 skill(name="uia", args={"tool": "uia_dump_tree", "tool_args": {"app_name": "..."}}) 获取控件树，再调用 uia_click/uia_type 等。
```

---

## 9. CLI 与 `run_task` 集成

### 9.1 `cli.py`

`create_agent()` 保持装配 `SkillTool()`。新增全局 `McpManager`：

```python
_mcp_manager: Optional[McpManager] = None

def get_mcp_manager() -> McpManager:
    global _mcp_manager
    if _mcp_manager is None:
        _mcp_manager = McpManager()
    return _mcp_manager
```

在 `main()` 中：

```python
async def main():
    manager = get_mcp_manager()
    await manager.start()
    try:
        agent = create_agent()
        result = run_task(agent, args.task)
        print(result)
    finally:
        await manager.stop()
```

注意 `run_task` 是同步的，但 `manager.start/stop` 是 async。使用 `asyncio.run(main())` 包装。

### 9.2 `run_task` 不变

MCP manager 在更外层（CLI）管理，不影响 `run_task` 的签名和行为。

---

## 10. 配置项

`config.py` 新增：

```python
# MCP built-in servers
mcp_playwright_enabled: bool = True
mcp_uia_enabled: bool = True
mcp_host_enabled: bool = False  # 是否对外暴露 host（独立启动时忽略）
```

`.env.example` 对应追加：

```text
# 内置 MCP server
MCP_PLAYWRIGHT_ENABLED=true
MCP_UIA_ENABLED=true
MCP_HOST_ENABLED=false
```

---

## 11. 错误处理

| 场景 | 行为 |
|---|---|
| MCP server 启动失败 | skill 返回 `（Playwright/UIA server 未启动）`，不拖垮主任务 |
| 工具调用返回 isError=True | skill 返回 `SkillResult(success=False, output=...)` |
| MCP 连接断开 | 尝试重连一次，失败则返回错误 |
| 非 Windows 调用 UIA | server 内工具返回 isError=True |
| Playwright 浏览器未安装 | server 内 `browser_launch` 返回错误并提示 `playwright install` |

---

## 12. 安全

- Playwright server 在子进程运行，与主进程隔离。
- UIA server 仅在 Windows 且 `mcp_uia_enabled=True` 时启动。
- Host 模式默认关闭；用户显式启用后才对外暴露工具。
- 所有 MCP server 只监听 stdio，不开放网络端口。

---

## 13. 测试策略

- `tests/test_mcp_client.py`：用假 MCP server 测试 `McpClient.connect/call_tool/list_tools/close`。
- `tests/test_mcp_manager.py`：mock client，验证 start/stop 生命周期和失败降级。
- `tests/test_mcp_playwright_server.py`：启动 Playwright server，调用 `browser_launch` + `browser_navigate` + `browser_get_text`；需浏览器二进制（integration 标记）。
- `tests/test_mcp_uia_server.py`：Windows-only；启动 UIA server，调用 `uia_dump_tree`（integration 标记）。
- `tests/test_skills_playwright.py`：mock `McpManager`，验证 skill 调用路径。
- `tests/test_skills_uia.py`：mock `McpManager`，验证 skill 调用路径。
- `tests/test_mcp_host.py`：启动 host 进程，验证 list_tools / call_tool 路由。

非集成测试默认跳过需要 Playwright 浏览器或真实 UIA 窗口的用例。

---

## 14. 范围边界（YAGNI）

**做**：
- MCP 基础设施（manager/client/host）。
- Playwright MCP server 与 skill。
- UIA MCP server 与 skill（Windows-only）。
- CLI 集成、配置、文档、测试。

**不做（后续）**：
- 远程 SSE MCP server。
- 多 browser / 多 page 并发管理。
- macOS Accessibility / Linux AT-SPI。
- MCP resource / sampling / prompts 完整实现（先只做 tools）。
- 自动下载 Playwright 浏览器二进制。

---

## 15. 自我审查

- **占位符**：无 TBD/TODO。
- **一致性**：skill 调用仍走现有 `SkillTool` → `SkillRegistry` → `Skill.run`；MCP client 只被 skills 使用。
- **范围**：一次可实现的完整 MCP 集成，覆盖两个目标 skill 和对外 host。
- **歧义**：MCP server 为 stdio 长驻进程；对外 host 默认关闭；Playwright/UIA 为核心依赖。
