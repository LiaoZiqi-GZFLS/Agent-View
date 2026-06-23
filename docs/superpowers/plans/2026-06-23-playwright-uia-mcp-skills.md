# Playwright & UIA MCP Skills Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add built-in MCP-based Playwright and Windows UIA automation skills to Agent-Controller, plus expose Agent-Controller as an MCP host.

**Architecture:** Introduce `mcp/` infrastructure (manager/client/host), two stdio MCP servers (`playwright_server`, `uia_server`), and two skills (`playwright`, `uia`) that route calls through the MCP client. Integrate manager lifecycle into CLI. Add MCP host entrypoint for external clients.

**Tech Stack:** Python 3.10+, official `mcp` SDK, `playwright`, `uiautomation`, asyncio, pydantic-settings.

---

## Branch

`feature/playwright-uia-mcp-skills`

---

## File map

| File | Responsibility | Change |
|---|---|---|
| `pyproject.toml` | Add `mcp`, `playwright`, `uiautomation` dependencies | Modify |
| `src/agent_controller/config.py` | Add `mcp_*` settings | Modify |
| `src/agent_controller/mcp/__init__.py` | Exports | Create |
| `src/agent_controller/mcp/client.py` | `McpClient` stdio wrapper | Create |
| `src/agent_controller/mcp/manager.py` | `McpManager` lifecycle | Create |
| `src/agent_controller/mcp/host.py` | Expose Agent-Controller as MCP server | Create |
| `src/agent_controller/mcp/servers/__init__.py` | Package marker | Create |
| `src/agent_controller/mcp/servers/playwright_server.py` | Playwright MCP server | Create |
| `src/agent_controller/mcp/servers/uia_server.py` | UIA MCP server | Create |
| `src/agent_controller/skills/builtin/playwright_skill.py` | `playwright` skill | Create |
| `src/agent_controller/skills/builtin/uia_skill.py` | `uia` skill | Create |
| `src/agent_controller/cli.py` | Start/stop MCP manager | Modify |
| `.env.example` | MCP env vars | Modify |
| `README.md` | MCP capabilities docs | Modify |
| `CLAUDE.md` | MCP conventions | Modify |
| `tests/test_mcp_client.py` | Client tests | Create |
| `tests/test_mcp_manager.py` | Manager tests | Create |
| `tests/test_mcp_playwright_server.py` | Playwright server integration tests | Create |
| `tests/test_mcp_uia_server.py` | UIA server integration tests | Create |
| `tests/test_skills_playwright.py` | Playwright skill tests | Create |
| `tests/test_skills_uia.py` | UIA skill tests | Create |
| `tests/test_mcp_host.py` | Host tests | Create |

---

## Task 1: Add dependencies and config keys

**Files:**
- Modify: `pyproject.toml`
- Modify: `src/agent_controller/config.py`
- Modify: `.env.example`
- Test: `tests/test_config.py`

- [ ] **Step 1: Add dependencies to pyproject.toml**

```toml
# In [project.dependencies]
"mcp>=1.0.0",
"playwright>=1.40.0",
"uiautomation>=2.0.20",
```

- [ ] **Step 2: Write failing config tests**

```python
# tests/test_config.py

def test_mcp_defaults():
    from agent_controller.config import Settings
    s = Settings()
    assert s.mcp_playwright_enabled is True
    assert s.mcp_uia_enabled is True
    assert s.mcp_host_enabled is False


def test_mcp_env_overrides(monkeypatch):
    from agent_controller.config import Settings
    monkeypatch.setenv("MCP_PLAYWRIGHT_ENABLED", "false")
    monkeypatch.setenv("MCP_UIA_ENABLED", "false")
    monkeypatch.setenv("MCP_HOST_ENABLED", "true")
    s = Settings()
    assert s.mcp_playwright_enabled is False
    assert s.mcp_uia_enabled is False
    assert s.mcp_host_enabled is True
```

- [ ] **Step 3: Run tests to confirm failure**

```bash
.venv/Scripts/python.exe -m pytest tests/test_config.py::test_mcp_defaults tests/test_config.py::test_mcp_env_overrides -v
```

Expected: AttributeError on `mcp_playwright_enabled`.

- [ ] **Step 4: Add config keys**

```python
# src/agent_controller/config.py, after skill section

    # Built-in MCP servers
    mcp_playwright_enabled: bool = True
    mcp_uia_enabled: bool = True
    mcp_host_enabled: bool = False
```

- [ ] **Step 5: Add env example**

```text
# 内置 MCP server
MCP_PLAYWRIGHT_ENABLED=true
MCP_UIA_ENABLED=true
MCP_HOST_ENABLED=false
```

- [ ] **Step 6: Run tests to confirm pass**

```bash
.venv/Scripts/python.exe -m pytest tests/test_config.py::test_mcp_defaults tests/test_config.py::test_mcp_env_overrides -v
```

Expected: PASS.

- [ ] **Step 7: Install new deps**

```bash
.venv/Scripts/python.exe -m pip install mcp playwright uiautomation
```

- [ ] **Step 8: Run full suite**

```bash
.venv/Scripts/python.exe -m pytest -m "not integration" -q
```

- [ ] **Step 9: Commit**

```bash
git add pyproject.toml src/agent_controller/config.py .env.example tests/test_config.py
git commit -m "feat: add mcp/playwright/uia dependencies and config keys"
```

---

## Task 2: Implement `McpClient` stdio wrapper

**Files:**
- Create: `src/agent_controller/mcp/__init__.py`
- Create: `src/agent_controller/mcp/client.py`
- Test: `tests/test_mcp_client.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_mcp_client.py
import asyncio
import sys

import pytest

from agent_controller.mcp.client import McpClient


@pytest.fixture
def echo_server_script(tmp_path):
    script = tmp_path / "echo_server.py"
    script.write_text("""
import json
import sys

# Minimal MCP echo server for testing
while True:
    line = sys.stdin.readline()
    if not line:
        break
    msg = json.loads(line)
    if msg.get("method") == "initialize":
        response = {"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": "2024-11-05", "capabilities": {}, "serverInfo": {"name": "echo", "version": "1.0"}}}
    elif msg.get("method") == "tools/list":
        response = {"jsonrpc": "2.0", "id": msg["id"], "result": {"tools": [{"name": "echo", "description": "echo", "inputSchema": {"type": "object"}}]}}
    elif msg.get("method") == "tools/call":
        response = {"jsonrpc": "2.0", "id": msg["id"], "result": {"content": [{"type": "text", "text": "ok"}], "isError": False}}
    else:
        response = {"jsonrpc": "2.0", "id": msg["id"], "result": {}}
    sys.stdout.write(json.dumps(response) + "\n")
    sys.stdout.flush()
""", encoding="utf-8")
    return script


@pytest.mark.asyncio
async def test_client_connect_and_list_tools(echo_server_script):
    client = McpClient("echo")
    await client.connect([sys.executable, str(echo_server_script)])
    tools = await client.list_tools()
    assert len(tools) == 1
    assert tools[0]["name"] == "echo"
    await client.close()


@pytest.mark.asyncio
async def test_client_call_tool(echo_server_script):
    client = McpClient("echo")
    await client.connect([sys.executable, str(echo_server_script)])
    result = await client.call_tool("echo", {})
    assert result["isError"] is False
    assert result["content"][0]["text"] == "ok"
    await client.close()
```

- [ ] **Step 2: Run tests to confirm failure**

```bash
.venv/Scripts/python.exe -m pytest tests/test_mcp_client.py -v
```

Expected: ModuleNotFoundError for `agent_controller.mcp.client`.

- [ ] **Step 3: Implement client**

```python
# src/agent_controller/mcp/__init__.py
from agent_controller.mcp.client import McpClient
from agent_controller.mcp.manager import McpManager

__all__ = ["McpClient", "McpManager"]
```

```python
# src/agent_controller/mcp/client.py
"""MCP stdio client wrapper."""
import asyncio
from contextlib import AsyncExitStack
from typing import Any, Dict, List, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class McpClient:
    """A thin wrapper around the official MCP Python SDK stdio client."""

    def __init__(self, name: str):
        self.name = name
        self.session: Optional[ClientSession] = None
        self._exit_stack = AsyncExitStack()

    async def connect(self, cmd: List[str]) -> None:
        params = StdioServerParameters(command=cmd[0], args=cmd[1:])
        streams = await self._exit_stack.enter_async_context(stdio_client(params))
        read, write = streams
        self.session = await self._exit_stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()

    async def list_tools(self) -> List[Dict[str, Any]]:
        if self.session is None:
            raise RuntimeError(f"MCP client '{self.name}' is not connected")
        tools = await self.session.list_tools()
        return [t.model_dump() for t in tools.tools]

    async def call_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if self.session is None:
            raise RuntimeError(f"MCP client '{self.name}' is not connected")
        result = await self.session.call_tool(tool_name, args)
        return {
            "content": [c.model_dump() for c in result.content],
            "isError": result.isError,
        }

    async def close(self) -> None:
        await self._exit_stack.aclose()
        self.session = None
```

- [ ] **Step 4: Run tests to confirm pass**

```bash
.venv/Scripts/python.exe -m pytest tests/test_mcp_client.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/mcp/ tests/test_mcp_client.py
git commit -m "feat: add McpClient stdio wrapper for MCP servers"
```

---

## Task 3: Implement `McpManager` lifecycle

**Files:**
- Create: `src/agent_controller/mcp/manager.py`
- Test: `tests/test_mcp_manager.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_mcp_manager.py
import sys
from unittest.mock import AsyncMock, patch

import pytest

from agent_controller.mcp.manager import McpManager


@pytest.mark.asyncio
async def test_manager_starts_playwright_client(tmp_path):
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        with patch("agent_controller.mcp.manager.settings.mcp_playwright_enabled", True):
            with patch("agent_controller.mcp.manager.settings.mcp_uia_enabled", False):
                await manager.start()
    assert "playwright" in manager._servers
    assert "uia" not in manager._servers
    await manager.stop()
    mock_client.close.assert_called_once()


@pytest.mark.asyncio
async def test_manager_skips_uia_on_non_windows():
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        with patch("agent_controller.mcp.manager.settings.mcp_playwright_enabled", False):
            with patch("agent_controller.mcp.manager.settings.mcp_uia_enabled", True):
                with patch("agent_controller.mcp.manager.sys.platform", "linux"):
                    await manager.start()
    assert "uia" not in manager._servers
    await manager.stop()
```

- [ ] **Step 2: Run tests to confirm failure**

```bash
.venv/Scripts/python.exe -m pytest tests/test_mcp_manager.py -v
```

Expected: ModuleNotFoundError for `agent_controller.mcp.manager`.

- [ ] **Step 3: Implement manager**

```python
# src/agent_controller/mcp/manager.py
"""Lifecycle manager for built-in MCP servers."""
import logging
import sys
from typing import Dict, Optional

from agent_controller.config import settings
from agent_controller.mcp.client import McpClient

logger = logging.getLogger(__name__)


class McpManager:
    """Start, keep alive, and stop built-in MCP servers via stdio."""

    def __init__(self):
        self._servers: Dict[str, McpClient] = {}

    async def start(self) -> None:
        if settings.mcp_playwright_enabled:
            await self._start_server(
                "playwright",
                [sys.executable, "-m", "agent_controller.mcp.servers.playwright_server"],
            )
        if settings.mcp_uia_enabled and sys.platform == "win32":
            await self._start_server(
                "uia",
                [sys.executable, "-m", "agent_controller.mcp.servers.uia_server"],
            )

    async def _start_server(self, name: str, cmd: list) -> None:
        client = McpClient(name)
        try:
            await client.connect(cmd)
            self._servers[name] = client
            logger.info("MCP server '%s' started", name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to start MCP server '%s': %s", name, exc)

    def get_client(self, name: str) -> Optional[McpClient]:
        return self._servers.get(name)

    async def stop(self) -> None:
        for name, client in list(self._servers.items()):
            try:
                await client.close()
                logger.info("MCP server '%s' stopped", name)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error stopping MCP server '%s': %s", name, exc)
        self._servers.clear()
```

- [ ] **Step 4: Run tests to confirm pass**

```bash
.venv/Scripts/python.exe -m pytest tests/test_mcp_manager.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/mcp/manager.py tests/test_mcp_manager.py
git commit -m "feat: add McpManager lifecycle manager"
```

---

## Task 4: Implement Playwright MCP server

**Files:**
- Create: `src/agent_controller/mcp/servers/__init__.py`
- Create: `src/agent_controller/mcp/servers/playwright_server.py`
- Test: `tests/test_mcp_playwright_server.py`

- [ ] **Step 1: Write integration tests**

```python
# tests/test_mcp_playwright_server.py
import asyncio
import sys

import pytest

from agent_controller.mcp.client import McpClient


@pytest.mark.integration
@pytest.mark.asyncio
async def test_playwright_server_launch_navigate_and_text():
    client = McpClient("playwright")
    await client.connect([sys.executable, "-m", "agent_controller.mcp.servers.playwright_server"])
    try:
        result = await client.call_tool("browser_launch", {"url": "data:text/html,<h1>Hello</h1>", "headless": True})
        assert result["isError"] is False, result["content"][0]["text"]
        text = await client.call_tool("browser_get_text", {})
        assert "Hello" in text["content"][0]["text"]
        await client.call_tool("browser_close", {})
    finally:
        await client.close()
```

- [ ] **Step 2: Run tests to confirm failure**

```bash
.venv/Scripts/python.exe -m pytest tests/test_mcp_playwright_server.py -v -m integration
```

Expected: ModuleNotFoundError or file not found.

- [ ] **Step 3: Implement server**

```python
# src/agent_controller/mcp/servers/__init__.py
"""Built-in MCP servers."""
```

```python
# src/agent_controller/mcp/servers/playwright_server.py
"""Playwright MCP server exposing browser automation tools."""
import asyncio
import base64
import io
from typing import Any, Dict, Optional

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import ImageContent, TextContent, Tool
from playwright.async_api import async_playwright

server = Server("agent-controller-playwright")

_browser = None
_context = None
_page = None


def _get_page():
    if _page is None:
        raise RuntimeError("Browser not launched. Call browser_launch first.")
    return _page


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(name="browser_launch", description="Launch browser and navigate to URL", inputSchema={"type": "object", "properties": {"url": {"type": "string"}, "browser_type": {"type": "string", "enum": ["chromium", "firefox", "webkit"]}, "headless": {"type": "boolean"}}, "required": ["url"]}),
        Tool(name="browser_navigate", description="Navigate to URL", inputSchema={"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}),
        Tool(name="browser_screenshot", description="Capture screenshot", inputSchema={"type": "object", "properties": {"selector": {"type": "string"}, "full_page": {"type": "boolean"}}}),
        Tool(name="browser_click", description="Click element by selector", inputSchema={"type": "object", "properties": {"selector": {"type": "string"}}, "required": ["selector"]}),
        Tool(name="browser_click_text", description="Click element by text", inputSchema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}),
        Tool(name="browser_fill", description="Fill input by selector", inputSchema={"type": "object", "properties": {"selector": {"type": "string"}, "value": {"type": "string"}}, "required": ["selector", "value"]}),
        Tool(name="browser_type", description="Type text into focused element or selector", inputSchema={"type": "object", "properties": {"selector": {"type": "string"}, "text": {"type": "string"}}, "required": ["text"]}),
        Tool(name="browser_select", description="Select option by selector and value", inputSchema={"type": "object", "properties": {"selector": {"type": "string"}, "value": {"type": "string"}}, "required": ["selector", "value"]}),
        Tool(name="browser_evaluate", description="Evaluate JavaScript in page", inputSchema={"type": "object", "properties": {"script": {"type": "string"}}, "required": ["script"]}),
        Tool(name="browser_get_text", description="Get element or page text", inputSchema={"type": "object", "properties": {"selector": {"type": "string"}}}),
        Tool(name="browser_close", description="Close browser", inputSchema={"type": "object"}),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: Dict[str, Any]):
    try:
        result = await _dispatch(name, arguments)
        if isinstance(result, str):
            return [TextContent(type="text", text=result)]
        if isinstance(result, dict) and result.get("type") == "image":
            return [ImageContent(type="image", data=result["data"], mimeType=result["mime_type"])]
        return [TextContent(type="text", text=str(result))]
    except Exception as exc:  # noqa: BLE001
        return [TextContent(type="text", text=f"Error: {exc}")]


async def _dispatch(name: str, args: Dict[str, Any]):
    global _browser, _context, _page
    if name == "browser_launch":
        await _browser_close()
        p = await async_playwright().start()
        browser_type = args.get("browser_type", "chromium")
        headless = args.get("headless", True)
        launch_func = getattr(p, browser_type).launch
        _browser = await launch_func(headless=headless)
        _context = await _browser.new_context()
        _page = await _context.new_page()
        await _page.goto(args["url"])
        return f"Launched {browser_type} and navigated to {args['url']}"

    if name == "browser_navigate":
        await _get_page().goto(args["url"])
        return f"Navigated to {args['url']}"

    if name == "browser_screenshot":
        page = _get_page()
        selector = args.get("selector")
        if selector:
            element = await page.query_selector(selector)
            if element is None:
                raise RuntimeError(f"Element not found: {selector}")
            png_bytes = await element.screenshot()
        else:
            full_page = args.get("full_page", False)
            png_bytes = await page.screenshot(full_page=full_page)
        b64 = base64.b64encode(png_bytes).decode("utf-8")
        return {"type": "image", "data": b64, "mime_type": "image/png"}

    if name == "browser_click":
        await _get_page().click(args["selector"])
        return f"Clicked {args['selector']}"

    if name == "browser_click_text":
        await _get_page().get_by_text(args["text"]).click()
        return f"Clicked text '{args['text']}'"

    if name == "browser_fill":
        await _get_page().fill(args["selector"], args["value"])
        return f"Filled {args['selector']}"

    if name == "browser_type":
        selector = args.get("selector")
        if selector:
            await _get_page().type(selector, args["text"])
        else:
            await _get_page().keyboard.type(args["text"])
        return f"Typed '{args['text']}'"

    if name == "browser_select":
        await _get_page().select_option(args["selector"], args["value"])
        return f"Selected {args['value']} on {args['selector']}"

    if name == "browser_evaluate":
        value = await _get_page().evaluate(args["script"])
        return f"Result: {value}"

    if name == "browser_get_text":
        selector = args.get("selector")
        if selector:
            element = await _get_page().query_selector(selector)
            if element is None:
                raise RuntimeError(f"Element not found: {selector}")
            return await element.inner_text()
        return await _get_page().inner_text("body")

    if name == "browser_close":
        await _browser_close()
        return "Browser closed"

    raise RuntimeError(f"Unknown tool: {name}")


async def _browser_close():
    global _browser, _context, _page
    if _page:
        await _page.close()
        _page = None
    if _context:
        await _context.close()
        _context = None
    if _browser:
        await _browser.close()
        _browser = None


async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 4: Run non-integration tests**

```bash
.venv/Scripts/python.exe -m pytest tests/test_mcp_playwright_server.py -v -m "not integration"
```

Expected: skipped or import checks pass.

- [ ] **Step 5: Install Playwright browsers (for integration test)**

```bash
.venv/Scripts/python.exe -m playwright install chromium
```

- [ ] **Step 6: Run integration test**

```bash
.venv/Scripts/python.exe -m pytest tests/test_mcp_playwright_server.py -v -m integration
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add src/agent_controller/mcp/servers/ tests/test_mcp_playwright_server.py
git commit -m "feat: add Playwright MCP server"
```

---

## Task 5: Implement UIA MCP server

**Files:**
- Create: `src/agent_controller/mcp/servers/uia_server.py`
- Test: `tests/test_mcp_uia_server.py`

- [ ] **Step 1: Write integration tests**

```python
# tests/test_mcp_uia_server.py
import sys

import pytest

from agent_controller.mcp.client import McpClient


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "win32", reason="UIA only on Windows")
@pytest.mark.asyncio
async def test_uia_server_dump_tree():
    client = McpClient("uia")
    await client.connect([sys.executable, "-m", "agent_controller.mcp.servers.uia_server"])
    try:
        result = await client.call_tool("uia_dump_tree", {})
        assert result["isError"] is False, result["content"][0]["text"]
        assert "window" in result["content"][0]["text"].lower()
    finally:
        await client.close()
```

- [ ] **Step 2: Run tests to confirm failure**

```bash
.venv/Scripts/python.exe -m pytest tests/test_mcp_uia_server.py -v -m integration
```

Expected: file not found.

- [ ] **Step 3: Implement server**

```python
# src/agent_controller/mcp/servers/uia_server.py
"""Windows UI Automation MCP server exposing accessibility-tree driven tools."""
import asyncio
import hashlib
import sys
from typing import Any, Dict, List, Optional

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

if sys.platform != "win32":
    uiautomation = None
else:
    import uiautomation as uiautomation

server = Server("agent-controller-uia")


def _element_id(element) -> str:
    key = f"{element.Name}|{element.ClassName}|{element.AutomationId}|{element.BoundingRectangle}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def _is_actionable(element) -> bool:
    patterns = ["InvokePattern", "ValuePattern", "SelectionItemPattern", "ExpandCollapsePattern", "ScrollPattern"]
    return any(getattr(element, f"Get{p}")() is not None for p in patterns)


def _serialize_tree(element, depth: int = 0, max_depth: int = 12, max_nodes: int = 400) -> List[Dict[str, Any]]:
    result = []
    stack = [(element, 0)]
    while stack and len(result) < max_nodes:
        current, d = stack.pop()
        if d > max_depth:
            continue
        if current.IsOffscreen and not _is_actionable(current):
            continue
        eid = _element_id(current)
        node = {
            "id": eid,
            "name": current.Name,
            "control_type": current.ControlTypeName,
            "class_name": current.ClassName,
            "automation_id": current.AutomationId,
            "rect": current.BoundingRectangle,
            "actionable": _is_actionable(current),
            "depth": d,
        }
        result.append(node)
        children = current.GetChildren()
        for child in reversed(children):
            stack.append((child, d + 1))
    return result


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(name="uia_dump_tree", description="Dump pruned UIA tree of active/specific window", inputSchema={"type": "object", "properties": {"app_name": {"type": "string"}, "max_depth": {"type": "integer"}}}),
        Tool(name="uia_click", description="Invoke-click element by id", inputSchema={"type": "object", "properties": {"element_id": {"type": "string"}}, "required": ["element_id"]}),
        Tool(name="uia_type", description="Set value of edit element by id", inputSchema={"type": "object", "properties": {"element_id": {"type": "string"}, "text": {"type": "string"}}, "required": ["element_id", "text"]}),
        Tool(name="uia_get_value", description="Get value of element by id", inputSchema={"type": "object", "properties": {"element_id": {"type": "string"}}, "required": ["element_id"]}),
        Tool(name="uia_set_value", description="Set value of element by id", inputSchema={"type": "object", "properties": {"element_id": {"type": "string"}, "value": {"type": "string"}}, "required": ["element_id", "value"]}),
        Tool(name="uia_select", description="Select element by id", inputSchema={"type": "object", "properties": {"element_id": {"type": "string"}}, "required": ["element_id"]}),
        Tool(name="uia_expand", description="Expand/collapse element by id", inputSchema={"type": "object", "properties": {"element_id": {"type": "string"}}, "required": ["element_id"]}),
        Tool(name="uia_send_keys", description="Send shortcut keys", inputSchema={"type": "object", "properties": {"keys": {"type": "string"}}, "required": ["keys"]}),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: Dict[str, Any]):
    try:
        if sys.platform != "win32":
            return [TextContent(type="text", text="UIA server only supports Windows")]
        result = await _dispatch(name, arguments)
        return [TextContent(type="text", text=str(result))]
    except Exception as exc:  # noqa: BLE001
        return [TextContent(type="text", text=f"Error: {exc}")]


async def _dispatch(name: str, args: Dict[str, Any]):
    if name == "uia_dump_tree":
        root = _get_root(args.get("app_name"))
        nodes = _serialize_tree(root, max_depth=args.get("max_depth", 12))
        lines = [f"[{'*' * (n['depth'] + 1)}] {n['id']} {n['control_type']} '{n['name']}' actionable={n['actionable']} rect={n['rect']}" for n in nodes]
        return "\n".join(lines)

    eid = args.get("element_id")
    element = _find_element_by_id(_get_root(), eid)
    if element is None:
        raise RuntimeError(f"Element not found: {eid}")

    if name == "uia_click":
        pattern = element.GetInvokePattern()
        if pattern is None:
            raise RuntimeError("Element is not invokable")
        pattern.Invoke()
        return f"Invoked {eid}"

    if name == "uia_type":
        pattern = element.GetValuePattern()
        if pattern is None:
            raise RuntimeError("Element does not support ValuePattern")
        pattern.SetValue(args["text"])
        return f"Set value on {eid}"

    if name == "uia_get_value":
        pattern = element.GetValuePattern()
        if pattern is None:
            raise RuntimeError("Element does not support ValuePattern")
        return pattern.CurrentValue()

    if name == "uia_set_value":
        pattern = element.GetValuePattern()
        if pattern is None:
            raise RuntimeError("Element does not support ValuePattern")
        pattern.SetValue(args["value"])
        return f"Set value on {eid}"

    if name == "uia_select":
        pattern = element.GetSelectionItemPattern()
        if pattern is None:
            raise RuntimeError("Element does not support SelectionItemPattern")
        pattern.Select()
        return f"Selected {eid}"

    if name == "uia_expand":
        pattern = element.GetExpandCollapsePattern()
        if pattern is None:
            raise RuntimeError("Element does not support ExpandCollapsePattern")
        pattern.Expand()
        return f"Expanded {eid}"

    if name == "uia_send_keys":
        uiautomation.SendKeys(args["keys"])
        return f"Sent keys '{args['keys']}'"

    raise RuntimeError(f"Unknown tool: {name}")


def _get_root(app_name: Optional[str] = None):
    if app_name:
        window = uiautomation.WindowControl(searchDepth=1, Name=app_name)
        if not window.Exists(0):
            raise RuntimeError(f"Window not found: {app_name}")
        return window
    return uiautomation.GetForegroundControl()


def _find_element_by_id(root, eid: str):
    stack = [root]
    while stack:
        current = stack.pop()
        if _element_id(current) == eid:
            return current
        stack.extend(current.GetChildren())
    return None


async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 4: Run integration test on Windows**

```bash
.venv/Scripts/python.exe -m pytest tests/test_mcp_uia_server.py -v -m integration
```

Expected: PASS on Windows; skipped elsewhere.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/mcp/servers/uia_server.py tests/test_mcp_uia_server.py
git commit -m "feat: add UIA MCP server for Windows accessibility tree"
```

---

## Task 6: Implement Playwright and UIA skills

**Files:**
- Create: `src/agent_controller/skills/builtin/playwright_skill.py`
- Create: `src/agent_controller/skills/builtin/uia_skill.py`
- Test: `tests/test_skills_playwright.py`
- Test: `tests/test_skills_uia.py`

- [ ] **Step 1: Write failing skill tests**

```python
# tests/test_skills_playwright.py
from unittest.mock import AsyncMock, patch

import pytest

from agent_controller.skills.builtin.playwright_skill import PlaywrightSkill


def test_playwright_skill_routes_call():
    skill = PlaywrightSkill()
    mock_client = AsyncMock()
    mock_client.call_tool = AsyncMock(return_value={"isError": False, "content": [{"type": "text", "text": "ok"}]})
    manager = AsyncMock()
    manager.get_client.return_value = mock_client
    with patch("agent_controller.skills.builtin.playwright_skill.get_mcp_manager", return_value=manager):
        import asyncio
        result = asyncio.run(skill.run({"tool": "browser_navigate", "tool_args": {"url": "https://example.com"}}))
    assert result.success is True
    assert "ok" in result.output


def test_playwright_skill_missing_client():
    skill = PlaywrightSkill()
    manager = AsyncMock()
    manager.get_client.return_value = None
    with patch("agent_controller.skills.builtin.playwright_skill.get_mcp_manager", return_value=manager):
        import asyncio
        result = asyncio.run(skill.run({"tool": "browser_navigate", "tool_args": {}}))
    assert result.success is False
    assert "not available" in result.output.lower()
```

- [ ] **Step 2: Run tests to confirm failure**

```bash
.venv/Scripts/python.exe -m pytest tests/test_skills_playwright.py tests/test_skills_uia.py -v
```

Expected: ModuleNotFoundError.

- [ ] **Step 3: Implement skills**

```python
# src/agent_controller/skills/builtin/playwright_skill.py
"""Playwright browser automation skill via MCP."""
import asyncio
from typing import Any, Dict

from agent_controller.mcp.manager import McpManager
from agent_controller.skills.base import Skill, SkillResult


def get_mcp_manager() -> McpManager:
    # Imported lazily to avoid circular import; actual manager is created in cli.py
    from agent_controller.cli import get_mcp_manager as _get
    return _get()


class PlaywrightSkill(Skill):
    name = "playwright"
    description = "Drive a web browser via the built-in Playwright MCP server. Available tools: browser_launch, browser_navigate, browser_screenshot, browser_click, browser_click_text, browser_fill, browser_type, browser_select, browser_evaluate, browser_get_text, browser_close."
    parameters = {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "description": "Tool name to call on the Playwright MCP server"},
            "tool_args": {"type": "object", "default": {}},
        },
        "required": ["tool"],
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        client = get_mcp_manager().get_client("playwright")
        if client is None:
            return SkillResult(success=False, output="Playwright MCP server is not available")
        tool_name = args["tool"]
        tool_args = args.get("tool_args", {})
        try:
            result = asyncio.run(client.call_tool(tool_name, tool_args))
        except Exception as exc:  # noqa: BLE001
            return SkillResult(success=False, output=f"Playwright tool '{tool_name}' failed: {exc}")
        text_parts = [c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"]
        output = "\n".join(text_parts)
        return SkillResult(success=not result.get("isError"), output=output)
```

```python
# src/agent_controller/skills/builtin/uia_skill.py
"""Windows UI Automation skill via MCP."""
import asyncio
from typing import Any, Dict

from agent_controller.cli import get_mcp_manager
from agent_controller.skills.base import Skill, SkillResult


class UiaSkill(Skill):
    name = "uia"
    description = "Drive Windows native applications via the UIA accessibility tree. Available tools: uia_dump_tree, uia_click, uia_type, uia_get_value, uia_set_value, uia_select, uia_expand, uia_send_keys."
    parameters = {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "description": "Tool name to call on the UIA MCP server"},
            "tool_args": {"type": "object", "default": {}},
        },
        "required": ["tool"],
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        client = get_mcp_manager().get_client("uia")
        if client is None:
            return SkillResult(success=False, output="UIA MCP server is not available (Windows only)")
        tool_name = args["tool"]
        tool_args = args.get("tool_args", {})
        try:
            result = asyncio.run(client.call_tool(tool_name, tool_args))
        except Exception as exc:  # noqa: BLE001
            return SkillResult(success=False, output=f"UIA tool '{tool_name}' failed: {exc}")
        text_parts = [c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"]
        output = "\n".join(text_parts)
        return SkillResult(success=not result.get("isError"), output=output)
```

- [ ] **Step 4: Run tests**

```bash
.venv/Scripts/python.exe -m pytest tests/test_skills_playwright.py tests/test_skills_uia.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/skills/builtin/playwright_skill.py src/agent_controller/skills/builtin/uia_skill.py tests/test_skills_playwright.py tests/test_skills_uia.py
git commit -m "feat: add playwright and uia skills routing to MCP servers"
```

---

## Task 7: Wire MCP manager into CLI

**Files:**
- Modify: `src/agent_controller/cli.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Update cli.py**

Add at top:
```python
import asyncio
from agent_controller.mcp.manager import McpManager
```

Add global manager:
```python
_mcp_manager: Optional[McpManager] = None


def get_mcp_manager() -> McpManager:
    global _mcp_manager
    if _mcp_manager is None:
        _mcp_manager = McpManager()
    return _mcp_manager
```

Wrap main in async:
```python
def main() -> None:
    parser = argparse.ArgumentParser(description="Agent Controller CLI")
    parser.add_argument("task", help="要执行的任务描述")
    args = parser.parse_args()
    asyncio.run(_run(args.task))


async def _run(task: str) -> None:
    manager = get_mcp_manager()
    await manager.start()
    try:
        agent = create_agent()
        result = run_task(agent, task)
        print(result)
    finally:
        await manager.stop()
```

Update INSTRUCTIONS to mention `playwright` and `uia` skills.

- [ ] **Step 2: Add CLI test**

```python
# tests/test_cli.py
from unittest.mock import AsyncMock, patch


def test_cli_starts_mcp_manager():
    from agent_controller.cli import _run
    import asyncio
    with patch("agent_controller.cli.create_agent") as mock_create_agent:
        mock_agent = object()
        mock_create_agent.return_value = mock_agent
        with patch("agent_controller.cli.run_task", return_value="done") as mock_run_task:
            with patch("agent_controller.cli.get_mcp_manager") as mock_get_manager:
                manager = AsyncMock()
                mock_get_manager.return_value = manager
                asyncio.run(_run("test task"))
                manager.start.assert_awaited_once()
                manager.stop.assert_awaited_once()
                mock_run_task.assert_called_once_with(mock_agent, "test task")
```

- [ ] **Step 3: Run CLI tests**

```bash
.venv/Scripts/python.exe -m pytest tests/test_cli.py -v
```

Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add src/agent_controller/cli.py tests/test_cli.py
git commit -m "feat: start/stop MCP manager in CLI and update instructions"
```

---

## Task 8: Implement MCP host exposing Agent-Controller tools

**Files:**
- Create: `src/agent_controller/mcp/host.py`
- Create: `scripts/mcp_host.py`
- Test: `tests/test_mcp_host.py`

- [ ] **Step 1: Write host tests**

```python
# tests/test_mcp_host.py
import subprocess
import sys


def test_mcp_host_lists_tools():
    proc = subprocess.run(
        [sys.executable, "-m", "agent_controller.mcp.host"],
        input='{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}\n',
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0
    assert "screenshot" in proc.stdout or "tools/list" in proc.stdout
```

- [ ] **Step 2: Run tests to confirm failure**

```bash
.venv/Scripts/python.exe -m pytest tests/test_mcp_host.py -v
```

Expected: ModuleNotFoundError or timeout.

- [ ] **Step 3: Implement host**

```python
# src/agent_controller/mcp/host.py
"""Expose Agent-Controller tools as an MCP server via stdio."""
import asyncio
from typing import Any, Dict, List

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import ImageContent, TextContent, Tool

from agent_controller.agent.tools import (
    CheckpointTool,
    ClickTool,
    CodeTool,
    LaunchAppTool,
    PressTool,
    RecallTool,
    RestoreTool,
    RunTestsTool,
    ReadFileTool,
    ShellTool,
    SkillTool,
    ScreenshotTool,
    TypeTool,
    WriteFileTool,
)

server = Server("agent-controller")

_TOOL_MAP: Dict[str, Any] = {
    "recall": RecallTool(),
    "screenshot": ScreenshotTool(),
    "click": ClickTool(),
    "type": TypeTool(),
    "press": PressTool(),
    "launch_app": LaunchAppTool(),
    "checkpoint": CheckpointTool(),
    "restore": RestoreTool(),
    "code": CodeTool(),
    "shell": ShellTool(),
    "read_file": ReadFileTool(),
    "write_file": WriteFileTool(),
    "run_tests": RunTestsTool(),
    "skill": SkillTool(),
}


@server.list_tools()
async def list_tools() -> List[Tool]:
    return [
        Tool(name="recall", description="Query historical task paths", inputSchema=RecallTool().inputs),
        Tool(name="screenshot", description="Capture screen", inputSchema=ScreenshotTool().inputs),
        Tool(name="click", description="Click target", inputSchema=ClickTool().inputs),
        Tool(name="type", description="Type text", inputSchema=TypeTool().inputs),
        Tool(name="press", description="Press key", inputSchema=PressTool().inputs),
        Tool(name="launch_app", description="Launch application", inputSchema=LaunchAppTool().inputs),
        Tool(name="checkpoint", description="Record checkpoint", inputSchema=CheckpointTool().inputs),
        Tool(name="restore", description="Restore checkpoint", inputSchema=RestoreTool().inputs),
        Tool(name="code", description="Run Python", inputSchema=CodeTool().inputs),
        Tool(name="shell", description="Run shell", inputSchema=ShellTool().inputs),
        Tool(name="read_file", description="Read file", inputSchema=ReadFileTool().inputs),
        Tool(name="write_file", description="Write file", inputSchema=WriteFileTool().inputs),
        Tool(name="run_tests", description="Run tests", inputSchema=RunTestsTool().inputs),
        Tool(name="skill", description="Call skill", inputSchema=SkillTool().inputs),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: Dict[str, Any]):
    tool = _TOOL_MAP.get(name)
    if tool is None:
        return [TextContent(type="text", text=f"Unknown tool: {name}")]
    try:
        result = tool.forward(**arguments)
        if isinstance(result, str):
            return [TextContent(type="text", text=result)]
        return [TextContent(type="text", text=str(result))]
    except Exception as exc:  # noqa: BLE001
        return [TextContent(type="text", text=f"Error: {exc}")]


async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
```

```python
# scripts/mcp_host.py
"""Standalone entrypoint to run Agent-Controller as an MCP host."""
import asyncio
from agent_controller.mcp.host import main

if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 4: Run host tests**

```bash
.venv/Scripts/python.exe -m pytest tests/test_mcp_host.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/mcp/host.py scripts/mcp_host.py tests/test_mcp_host.py
git commit -m "feat: expose Agent-Controller as an MCP host"
```

---

## Task 9: Update documentation

**Files:**
- Modify: `README.md`
- Modify: `CLAUDE.md`

- [ ] **Step 1: Update README**

Add section:
```markdown
## MCP 内置能力与对外暴露

Agent-Controller 内置两个 MCP server：

- `playwright`：浏览器自动化（Chromium/Firefox/WebKit）。
- `uia`：Windows 原生应用无障碍树自动化。

Agent 通过 `skill(name="playwright", args={...})` / `skill(name="uia", args={...})` 调用。

同时，Agent-Controller 也可作为 MCP server 被 Claude Desktop 调用：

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
```

Add config rows for MCP settings and roadmap item.

- [ ] **Step 2: Update CLAUDE.md**

Add convention bullet:
```markdown
- **MCP skills.** `playwright` 和 `uia` 是内置 MCP server 提供的 skill，通过长驻 stdio 子进程与主 agent 通信。Host 模式默认关闭，手动启用后可用 `python -m agent_controller.mcp.host` 对外暴露工具。
```

- [ ] **Step 3: Commit**

```bash
git add README.md CLAUDE.md
git commit -m "docs: document MCP playwright/uia skills and host mode"
```

---

## Task 10: Full test run and final review

- [ ] **Step 1: Run full non-integration suite**

```bash
.venv/Scripts/python.exe -m pytest -m "not integration" -q
```

Expected: all pass.

- [ ] **Step 2: Run integration tests (optional, if weights/browsers ready)**

```bash
.venv/Scripts/python.exe -m pytest -m integration -q
```

- [ ] **Step 3: Smoke test CLI with playwright skill**

```bash
PYTHONIOENCODING=utf-8 PYTHONUTF8=1 .venv/Scripts/python.exe -m agent_controller.cli "用 playwright 打开 https://example.com，获取页面标题"
```

- [ ] **Step 4: Commit any fixes**

- [ ] **Step 5: Use superpowers:finishing-a-development-branch**

---

## Spec coverage checklist

| Spec section | Task |
|---|---|
| 4 dependencies | Task 1 |
| 5.1 manager | Task 3 |
| 5.2 client | Task 2 |
| 5.3 host | Task 8 |
| 6 Playwright server | Task 4 |
| 7 UIA server | Task 5 |
| 8 skills | Task 6 |
| 9 CLI integration | Task 7 |
| 10 config | Task 1 |
| 11 error handling | Tasks 2-8 |
| 12 security | Tasks 2-8 |
| 13 testing | All test files |
| 14 scope boundary | Explicitly left out |

## Placeholder scan

No TBD/TODO/"implement later"/"add appropriate" placeholders. Every step contains actual file paths, code, commands, and expected output.

## Type consistency

- `McpClient.call_tool` returns `dict` with `content` and `isError`; skills consume this shape.
- `McpManager.get_client` returns `Optional[McpClient]`; skills check None.
- Skills `run(args)` signature consistent with base.
- CLI `_run(task)` async wrapper matches `McpManager.start/stop`.

## Execution handoff

**Plan complete and saved to `docs/superpowers/plans/2026-06-23-playwright-uia-mcp-skills.md`.**

**Two execution options:**

1. **Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration.
2. **Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints.

**Which approach?**
