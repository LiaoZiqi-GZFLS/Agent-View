# Open-WebSearch MCP Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the keyless multi-engine Open-WebSearch MCP server as an opt-in (default-off) built-in web-search tool, plus a proxy skill (`open_websearch`) and an always-on setup/guidance skill (`open_websearch_setup`).

**Architecture:** Open-WebSearch becomes the second external `npx`/Node stdio MCP server (after Firecrawl). `McpManager.start()` launches it gated by a single flag (no credential gate — it is keyless), injecting `MODE=stdio` plus optional engine/proxy env. Two new auto-discovered `Skill` subclasses live under `skills/builtin/`: a structural clone of `duckduckgo_skill.py` that proxies tool calls, and a no-MCP-dependency guidance skill that always returns setup instructions (including the upstream `npx skills add` command) with a best-effort `npx`/`node` presence probe. All behavior is best-effort: a missing runtime, disabled flag, or any error degrades silently and never breaks the running task.

**Tech Stack:** Python 3.10+, `pydantic-settings`, the project's `McpManager`/`McpClient` (stdio-only), `Skill`/`SkillResult`, `shutil`, pytest with `unittest.mock`.

**Spec:** `docs/superpowers/specs/2026-06-30-open-websearch-design.md`

---

## File Structure

| File | Action | Responsibility |
|------|--------|----------------|
| `src/agent_controller/config.py` | modify | add 5 settings flags (gate + engine/proxy) |
| `src/agent_controller/mcp/manager.py` | modify | gated registration block injecting `MODE=stdio` + engine/proxy env |
| `src/agent_controller/skills/builtin/open_websearch_skill.py` | create | proxy skill forwarding tool calls to the live client |
| `src/agent_controller/skills/builtin/open_websearch_setup_skill.py` | create | always-on setup/guidance skill (no MCP dependency) |
| `.env.example` | modify | document the 5 flags |
| `CLAUDE.md` | modify | document the server + skills |
| `tests/test_skills_open_websearch.py` | create | proxy skill routing/missing-client/error tests |
| `tests/test_skills_open_websearch_setup.py` | create | guidance content + probe-branch tests |
| `tests/test_mcp_manager.py` | modify | registration + config-default tests |
| `tests/test_mcp_manager_firecrawl.py` | modify | extend `_disable_other_servers` to disable open_websearch |

---

## Tasks

### Task 1: Add config flags

**Files:**
- Modify: `src/agent_controller/config.py:208` (after `mcp_duckduckgo_enabled`)
- Test: `tests/test_mcp_manager.py`

- [ ] **Step 1: Write the failing test**

Add to the end of `tests/test_mcp_manager.py`:

```python
def test_open_websearch_config_defaults():
    from agent_controller.config import Settings
    s = Settings()
    assert s.mcp_open_websearch_enabled is False
    assert s.open_websearch_default_engine == "bing"
    assert s.open_websearch_allowed_engines == ""
    assert s.open_websearch_use_proxy is False
    assert s.open_websearch_proxy_url == ""
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_mcp_manager.py::test_open_websearch_config_defaults -q`
Expected: FAIL with `AttributeError: 'Settings' object has no attribute 'mcp_open_websearch_enabled'`

- [ ] **Step 3: Add the flags**

In `src/agent_controller/config.py`, immediately after the line `mcp_duckduckgo_enabled: bool = True` (line 208), insert:

```python

    # Open-WebSearch MCP server (external, npx/Node). Keyless multi-engine web
    # search (bing/baidu/brave/exa/duckduckgo/csdn/juejin/startpage/sogou).
    # Useful where DuckDuckGo is unreachable (e.g. mainland China). Default off
    # because it needs a Node/npx runtime.
    mcp_open_websearch_enabled: bool = False
    open_websearch_default_engine: str = "bing"      # -> DEFAULT_SEARCH_ENGINE
    open_websearch_allowed_engines: str = ""          # -> ALLOWED_SEARCH_ENGINES (empty = all)
    open_websearch_use_proxy: bool = False            # -> USE_PROXY (restricted regions)
    open_websearch_proxy_url: str = ""                # -> PROXY_URL
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_mcp_manager.py::test_open_websearch_config_defaults -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/config.py tests/test_mcp_manager.py
git commit -m "feat(config): add Open-WebSearch MCP settings flags

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 2: Register the server in McpManager

**Files:**
- Modify: `src/agent_controller/mcp/manager.py` (append to `start()` after the Firecrawl block)
- Modify: `tests/test_mcp_manager_firecrawl.py:8-12` (extend `_disable_other_servers`)
- Test: `tests/test_mcp_manager.py`

- [ ] **Step 1: Read the current `start()` method**

Run: `pytest -q` is not needed yet; first open `src/agent_controller/mcp/manager.py` and locate the end of the Firecrawl registration block (the block guarded by `if settings.mcp_firecrawl_enabled and (settings.firecrawl_api_key or settings.firecrawl_api_url):`) and the DuckDuckGo block. The new block is appended after the last existing server block, before the method returns. Confirm `os` and `sys` are imported at the top of the file (they are used by the Firecrawl/DuckDuckGo blocks).

- [ ] **Step 2: Write the failing tests**

Add to the end of `tests/test_mcp_manager.py`:

```python
@pytest.mark.asyncio
async def test_manager_skips_open_websearch_when_disabled():
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        with patch("agent_controller.mcp.manager.settings.mcp_playwright_enabled", False):
            with patch("agent_controller.mcp.manager.settings.mcp_uia_enabled", False):
                with patch("agent_controller.mcp.manager.settings.mcp_context7_enabled", False):
                    with patch("agent_controller.mcp.manager.settings.mcp_duckduckgo_enabled", False):
                        with patch("agent_controller.mcp.manager.settings.mcp_open_websearch_enabled", False):
                            await manager.start()
    assert "open_websearch" not in manager._servers
    await manager.stop()


@pytest.mark.asyncio
async def test_manager_starts_open_websearch_with_engine_and_proxy_env():
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        with patch("agent_controller.mcp.manager.settings.mcp_playwright_enabled", False):
            with patch("agent_controller.mcp.manager.settings.mcp_uia_enabled", False):
                with patch("agent_controller.mcp.manager.settings.mcp_context7_enabled", False):
                    with patch("agent_controller.mcp.manager.settings.mcp_duckduckgo_enabled", False):
                        with patch("agent_controller.mcp.manager.settings.mcp_open_websearch_enabled", True):
                            with patch("agent_controller.mcp.manager.settings.open_websearch_default_engine", "baidu"):
                                with patch("agent_controller.mcp.manager.settings.open_websearch_allowed_engines", "bing,baidu"):
                                    with patch("agent_controller.mcp.manager.settings.open_websearch_use_proxy", True):
                                        with patch("agent_controller.mcp.manager.settings.open_websearch_proxy_url", "http://127.0.0.1:7890"):
                                            await manager.start()
    assert "open_websearch" in manager._servers
    cmd, env = mock_client.connect.await_args.args
    assert "open-websearch@latest" in cmd
    assert env["MODE"] == "stdio"
    assert env["DEFAULT_SEARCH_ENGINE"] == "baidu"
    assert env["ALLOWED_SEARCH_ENGINES"] == "bing,baidu"
    assert env["USE_PROXY"] == "true"
    assert env["PROXY_URL"] == "http://127.0.0.1:7890"
    await manager.stop()
    mock_client.close.assert_called_once()
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/test_mcp_manager.py::test_manager_starts_open_websearch_with_engine_and_proxy_env -q`
Expected: FAIL — `"open_websearch" not in manager._servers` (the registration block does not exist yet).

- [ ] **Step 4: Add the registration block**

In `src/agent_controller/mcp/manager.py`, append to `McpManager.start()` after the last existing server block (after the DuckDuckGo block):

```python
        if settings.mcp_open_websearch_enabled:
            env = dict(os.environ)
            env["MODE"] = "stdio"
            if settings.open_websearch_default_engine:
                env["DEFAULT_SEARCH_ENGINE"] = settings.open_websearch_default_engine
            if settings.open_websearch_allowed_engines:
                env["ALLOWED_SEARCH_ENGINES"] = settings.open_websearch_allowed_engines
            if settings.open_websearch_use_proxy:
                env["USE_PROXY"] = "true"
                if settings.open_websearch_proxy_url:
                    env["PROXY_URL"] = settings.open_websearch_proxy_url
            if sys.platform == "win32":
                cmd = ["cmd", "/c", "npx", "-y", "open-websearch@latest"]
            else:
                cmd = ["npx", "-y", "open-websearch@latest"]
            await self._start_server("open_websearch", cmd, env)
```

- [ ] **Step 5: Extend the Firecrawl test helper so its full-Mock settings disable open_websearch**

In `tests/test_mcp_manager_firecrawl.py`, update `_disable_other_servers` (lines 8-12) to add the new flag — otherwise the Mock auto-truthifies `st.mcp_open_websearch_enabled`, starting open_websearch too and breaking `connect.assert_awaited_once()`:

```python
def _disable_other_servers(st):
    st.mcp_playwright_enabled = False
    st.mcp_uia_enabled = False
    st.mcp_context7_enabled = False
    st.mcp_duckduckgo_enabled = False
    st.mcp_open_websearch_enabled = False
```

- [ ] **Step 6: Run the manager test suites to verify they pass**

Run: `pytest tests/test_mcp_manager.py tests/test_mcp_manager_firecrawl.py -q`
Expected: PASS (all existing + new tests green).

- [ ] **Step 7: Commit**

```bash
git add src/agent_controller/mcp/manager.py tests/test_mcp_manager.py tests/test_mcp_manager_firecrawl.py
git commit -m "feat(mcp): register Open-WebSearch server gated and keyless

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 3: Create the `open_websearch` proxy skill

**Files:**
- Create: `src/agent_controller/skills/builtin/open_websearch_skill.py`
- Test: `tests/test_skills_open_websearch.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_skills_open_websearch.py`:

```python
"""Tests for Open-WebSearch skill routing to the MCP server."""
from unittest.mock import Mock, patch

from agent_controller.skills.builtin.open_websearch_skill import OpenWebSearchSkill


def test_open_websearch_skill_routes_search():
    skill = OpenWebSearchSkill()
    mock_client = Mock()
    mock_client.call_tool_sync = Mock(
        return_value={
            "isError": False,
            "content": [
                {"type": "text", "text": "1. Result Title\n   https://x\n   snippet"}
            ],
        }
    )
    manager = Mock()
    manager.get_client.return_value = mock_client
    with patch(
        "agent_controller.skills.builtin.open_websearch_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run(
            {
                "tool": "search",
                "tool_args": {"query": "python asyncio", "limit": 5},
            }
        )
    assert result.success is True
    assert "Result Title" in result.output
    mock_client.call_tool_sync.assert_called_once_with(
        "search",
        {"query": "python asyncio", "limit": 5},
    )


def test_open_websearch_skill_missing_client_points_to_setup():
    skill = OpenWebSearchSkill()
    manager = Mock()
    manager.get_client.return_value = None
    with patch(
        "agent_controller.skills.builtin.open_websearch_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run({"tool": "search", "tool_args": {"query": "x"}})
    assert result.success is False
    assert "not available" in result.output.lower()
    assert "open_websearch_setup" in result.output


def test_open_websearch_skill_tool_error():
    skill = OpenWebSearchSkill()
    mock_client = Mock()
    mock_client.call_tool_sync = Mock(side_effect=RuntimeError("connection failed"))
    manager = Mock()
    manager.get_client.return_value = mock_client
    with patch(
        "agent_controller.skills.builtin.open_websearch_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run({"tool": "search", "tool_args": {"query": "x"}})
    assert result.success is False
    assert "failed" in result.output.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_skills_open_websearch.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.skills.builtin.open_websearch_skill'`

- [ ] **Step 3: Create the proxy skill**

Create `src/agent_controller/skills/builtin/open_websearch_skill.py`:

```python
"""Skill proxying tool calls to the Open-WebSearch MCP server."""
from typing import Any, Dict

from ...mcp.manager import get_mcp_manager
from ..base import Skill, SkillResult


class OpenWebSearchSkill(Skill):
    name = "open_websearch"
    description = (
        "Free keyless multi-engine web search via the Open-WebSearch MCP server "
        "(default off; run 'open_websearch_setup' to enable). Tools: 'search' "
        "(query, limit, engines[], searchMode -> ranked "
        "title/url/description/source/engine), 'fetchWebContent' (url, maxChars -> "
        "page text), 'fetchGithubReadme' (url -> README), 'fetchCsdnArticle' (url), "
        "'fetchJuejinArticle' (url), 'fetchLinuxDoArticle' (url). Engines: bing, "
        "baidu, brave, exa, duckduckgo, csdn, juejin, startpage, sogou."
    )
    parameters = {
        "type": "object",
        "properties": {
            "tool": {
                "type": "string",
                "description": "The Open-WebSearch tool to call.",
            },
            "tool_args": {
                "type": "object",
                "description": "Arguments forwarded to the tool.",
                "default": {},
            },
        },
        "required": ["tool"],
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        client = get_mcp_manager().get_client("open_websearch")
        if client is None:
            return SkillResult(
                success=False,
                output="Open-WebSearch MCP server is not available. Invoke the "
                "'open_websearch_setup' skill to learn how to enable and configure it.",
            )
        tool_name = args["tool"]
        tool_args = args.get("tool_args", {})
        try:
            result = client.call_tool_sync(tool_name, tool_args)
        except Exception as exc:  # noqa: BLE001
            return SkillResult(
                success=False,
                output=f"Open-WebSearch tool '{tool_name}' failed: {exc}",
            )
        text_parts = [
            c.get("text", "")
            for c in result.get("content", [])
            if c.get("type") == "text"
        ]
        return SkillResult(
            success=not result.get("isError"),
            output="\n".join(text_parts),
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_skills_open_websearch.py -q`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/skills/builtin/open_websearch_skill.py tests/test_skills_open_websearch.py
git commit -m "feat(skills): add open_websearch proxy skill

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 4: Create the `open_websearch_setup` guidance skill

**Files:**
- Create: `src/agent_controller/skills/builtin/open_websearch_setup_skill.py`
- Test: `tests/test_skills_open_websearch_setup.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_skills_open_websearch_setup.py`:

```python
"""Tests for the Open-WebSearch setup/guidance skill."""
from unittest.mock import patch

from agent_controller.skills.builtin.open_websearch_setup_skill import (
    OpenWebSearchSetupSkill,
)


def test_setup_skill_returns_guidance():
    skill = OpenWebSearchSetupSkill()
    result = skill.run({})
    assert result.success is True
    assert "MCP_OPEN_WEBSEARCH_ENABLED" in result.output
    assert (
        "npx skills add https://github.com/Aas-ee/open-webSearch"
        in result.output
    )
    # Mentions at least one engine name.
    assert "bing" in result.output.lower()


def test_setup_skill_reports_runtime_found():
    skill = OpenWebSearchSetupSkill()
    with patch(
        "agent_controller.skills.builtin.open_websearch_setup_skill.shutil.which",
        return_value="C:/path/to/npx",
    ):
        result = skill.run({})
    assert "found" in result.output.lower()


def test_setup_skill_reports_runtime_not_found():
    skill = OpenWebSearchSetupSkill()
    with patch(
        "agent_controller.skills.builtin.open_websearch_setup_skill.shutil.which",
        return_value=None,
    ):
        result = skill.run({})
    assert result.success is True
    assert "not found" in result.output.lower()


def test_setup_skill_probe_failure_degrades():
    skill = OpenWebSearchSetupSkill()
    with patch(
        "agent_controller.skills.builtin.open_websearch_setup_skill.shutil.which",
        side_effect=OSError("boom"),
    ):
        result = skill.run({})
    assert result.success is True
    assert "unknown" in result.output.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_skills_open_websearch_setup.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.skills.builtin.open_websearch_setup_skill'`

- [ ] **Step 3: Create the setup skill**

Create `src/agent_controller/skills/builtin/open_websearch_setup_skill.py`:

```python
"""Always-on guidance skill explaining how to enable/configure Open-WebSearch."""
import shutil
from typing import Any, Dict

from ..base import Skill, SkillResult


class OpenWebSearchSetupSkill(Skill):
    name = "open_websearch_setup"
    description = (
        "How to enable and configure the Open-WebSearch MCP server (keyless "
        "multi-engine web search). Returns step-by-step setup guidance: Node/npx "
        "prerequisites, the .env flags to set, the upstream `npx skills add` "
        "command, and proxy configuration for restricted regions. Takes no "
        "arguments."
    )
    parameters = {"type": "object", "properties": {}}

    def run(self, args: Dict[str, Any]) -> SkillResult:
        try:
            npx = "found" if shutil.which("npx") else "NOT FOUND"
            node = "found" if shutil.which("node") else "NOT FOUND"
            detected = f"Detected: npx={npx}, node={node}"
        except Exception:  # noqa: BLE001
            detected = "Detected: runtime status unknown (probe failed)"

        guidance = f"""Open-WebSearch MCP — setup guide

1. What & why
   Open-WebSearch is a free, keyless MCP server that scrapes multiple search
   engines (bing, baidu, brave, exa, duckduckgo, csdn, juejin, startpage,
   sogou). It is the go-to web-search path when DuckDuckGo is blocked (e.g.
   mainland China). No API key required.

2. Prerequisite — Node.js + npx
   The server runs via `npx -y open-websearch@latest`, so you need Node.js
   (check with `node -v` and `npx -v`).
   {detected}

3. Enable in this project
   In your .env set:
     MCP_OPEN_WEBSEARCH_ENABLED=true
   Optional tuning:
     OPEN_WEBSEARCH_DEFAULT_ENGINE=bing        # bing/baidu/brave/exa/duckduckgo/...
     OPEN_WEBSEARCH_ALLOWED_ENGINES=           # comma list; empty = all
     OPEN_WEBSEARCH_USE_PROXY=false
     OPEN_WEBSEARCH_PROXY_URL=
   Restart the agent, then call the `open_websearch` skill, e.g.
     {{"tool": "search", "tool_args": {{"query": "python asyncio", "limit": 5}}}}

4. Install the upstream agent skill (optional)
   npx skills add https://github.com/Aas-ee/open-webSearch --skill open-websearch

5. China proxy
   If engines are unreachable directly, route through a local proxy:
     OPEN_WEBSEARCH_USE_PROXY=true
     OPEN_WEBSEARCH_PROXY_URL=http://127.0.0.1:7890
"""
        return SkillResult(success=True, output=guidance)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_skills_open_websearch_setup.py -q`
Expected: PASS (4 tests).

Note: the `not found` assertion matches the `NOT FOUND` status string case-insensitively; the `unknown` assertion matches the probe-failure line.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/skills/builtin/open_websearch_setup_skill.py tests/test_skills_open_websearch_setup.py
git commit -m "feat(skills): add open_websearch_setup guidance skill

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 5: Document the feature

**Files:**
- Modify: `.env.example` (after the Firecrawl/DuckDuckGo block)
- Modify: `CLAUDE.md` (the mcp/ bullet)

- [ ] **Step 1: Locate the Firecrawl/DuckDuckGo block in `.env.example`**

Open `.env.example` and find the existing Firecrawl/DuckDuckGo MCP block (search for `FIRECRAWL` or `DUCKDUCKGO`). The new block goes immediately after it.

- [ ] **Step 2: Append the Open-WebSearch block to `.env.example`**

Insert after the Firecrawl/DuckDuckGo block:

```text

# Open-WebSearch MCP（外部 npx/Node）：免密钥多引擎网络搜索
# （bing/baidu/brave/exa/duckduckgo/csdn/juejin/startpage/sogou）。
# 适合 DuckDuckGo 不可用（如中国大陆）的场景。默认关闭（需要 Node/npx 运行时）。
MCP_OPEN_WEBSEARCH_ENABLED=false
OPEN_WEBSEARCH_DEFAULT_ENGINE=bing
OPEN_WEBSEARCH_ALLOWED_ENGINES=
OPEN_WEBSEARCH_USE_PROXY=false
OPEN_WEBSEARCH_PROXY_URL=
```

- [ ] **Step 3: Update the mcp/ bullet in `CLAUDE.md`**

In `CLAUDE.md`, find the **mcp/** architecture bullet (the one describing the built-in MCP clients, ending with the DuckDuckGo description). Append, at the end of that DuckDuckGo sentence/block, a new sentence:

```text
 **Open-WebSearch** is the second external (npx/Node) built-in MCP server (after Firecrawl): a keyless multi-engine scraper (bing/baidu/brave/exa/duckduckgo/csdn/juejin/startpage/sogou), launched via `cmd /c npx -y open-websearch@latest` (Windows) with `MODE=stdio` + optional `DEFAULT_SEARCH_ENGINE`/`ALLOWED_SEARCH_ENGINES`/`USE_PROXY`/`PROXY_URL` env. Gated by `MCP_OPEN_WEBSEARCH_ENABLED` (default **off**, no credential gate — it is keyless), it complements DuckDuckGo (the keyless default, often blocked in China) and Firecrawl (key-gated). The `open_websearch` skill proxies `search`/`fetchWebContent`/`fetchGithubReadme`/`fetchCsdnArticle`/`fetchJuejinArticle`/`fetchLinuxDoArticle`; the always-on `open_websearch_setup` skill returns configuration guidance (Node/npx prereq probe, the `.env` flags, the upstream `npx skills add https://github.com/Aas-ee/open-webSearch --skill open-websearch` command, and proxy setup) and has no MCP dependency.
```

- [ ] **Step 4: Commit**

```bash
git add .env.example CLAUDE.md
git commit -m "docs(mcp): document Open-WebSearch server and skills

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Verification

1. **Targeted suites:**
   ```bash
   pytest tests/test_skills_open_websearch.py tests/test_skills_open_websearch_setup.py tests/test_mcp_manager.py tests/test_mcp_manager_firecrawl.py -q
   ```
   Expected: all pass.

2. **Skill auto-discovery smoke test:**
   ```bash
   python -c "from agent_controller.skills.registry import SkillRegistry; r = SkillRegistry(); names = {s.name for s in r.all()}; assert 'open_websearch' in names; assert 'open_websearch_setup' in names; print('skills discovered OK')"
   ```
   (If `SkillRegistry`'s listing method is not `all()`, use the project's actual accessor — confirm by reading `skills/registry.py`. The point is both skills self-register.)

3. **Full non-integration regression:**
   ```bash
   pytest -m "not integration" -q
   ```
   Expected: only the documented pre-existing env failures, zero new regressions.
