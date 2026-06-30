# Open-WebSearch MCP Integration — Design Spec

**Date:** 2026-06-30
**Status:** Approved (design phase)
**Topic:** Add the keyless multi-engine [Open-WebSearch](https://github.com/Aas-ee/open-webSearch) MCP server as an opt-in built-in web-search tool, plus an agent-facing setup/guidance skill.

---

## 1. Motivation

The project already ships keyless DuckDuckGo search (default on) and key-gated Firecrawl
search (default off). DuckDuckGo is frequently **unreachable from mainland China**, which
leaves users there without a working default web-search path. Open-WebSearch is a free,
**keyless** MCP server that scrapes multiple engines (bing, baidu, brave, exa, duckduckgo,
csdn, juejin, startpage, sogou), so it provides a China-viable alternative without API keys.

It is launched exactly like Firecrawl — an external `npx`/Node stdio MCP subprocess — so it
reuses the existing `env` channel on `McpClient.connect`. The one new wrinkle the user asked
for: **a skill that teaches the agent how to enable and configure this MCP**, embedding the
upstream `npx skills add …` command.

## 2. Scope

**In scope**

- Register Open-WebSearch as a built-in MCP server, **gated, default off** (needs a Node/npx runtime).
- A proxy skill `open_websearch` that forwards `search` + the fetch tools to the live MCP client.
- A setup/guidance skill `open_websearch_setup` that always returns configuration instructions
  (no MCP dependency), including the upstream `npx skills add` command and a best-effort
  `npx`/`node` presence probe.
- Five new settings flags (gate + engine/proxy config).
- Docs: `.env.example` + `CLAUDE.md`.
- Tests for the skills, the manager registration, and config defaults.

**Out of scope (YAGNI)**

- HTTP/SSE transport or a long-lived `open-websearch serve` daemon (the codebase's `McpClient`
  is stdio-only; adding HTTP is a separate, larger effort).
- Browser-enhanced Bing fallback (`SEARCH_MODE=playwright`, Playwright install) — left to the
  user's own env if they want it; not wired through settings.
- Changing the existing DuckDuckGo default. DuckDuckGo stays default-on; Open-WebSearch is
  purely additive and opt-in.
- Auto-running `npx skills add` or auto-editing `.env`. The setup skill **explains**; it does
  not mutate the environment.

## 3. Architecture

Open-WebSearch becomes the **second external npx/Node built-in MCP server** (after Firecrawl).
All three new behaviors are best-effort and degrade silently when the runtime is absent.

```
cli.get_mcp_manager().start()
  └─ if mcp_open_websearch_enabled:
       _start_server("open_websearch", ["cmd","/c","npx","-y","open-websearch@latest"], env)   # win32
       _start_server("open_websearch", ["npx","-y","open-websearch@latest"], env)              # posix

agent → Skill "open_websearch"        → get_client("open_websearch").call_tool_sync(tool, tool_args)
agent → Skill "open_websearch_setup"  → static guidance (no MCP), best-effort npx/node probe
```

| Component | File | Responsibility | Depends on |
|---|---|---|---|
| MCP registration | `src/agent_controller/mcp/manager.py` (modify) | Launch the server in stdio mode, gated, with engine/proxy env | `settings`, `McpClient`, `os`, `sys` |
| Config flags | `src/agent_controller/config.py` (modify) | Gate + engine/proxy settings | `pydantic-settings` |
| Proxy skill | `src/agent_controller/skills/builtin/open_websearch_skill.py` (create) | Forward tool calls to the live client | `get_mcp_manager()`, `Skill`/`SkillResult` |
| Setup skill | `src/agent_controller/skills/builtin/open_websearch_setup_skill.py` (create) | Always-on configuration guidance | `Skill`/`SkillResult`, `shutil` |
| Env docs | `.env.example` (modify) | Document the five flags | — |
| Architecture docs | `CLAUDE.md` (modify) | Document the new server + skills | — |

The `SkillRegistry` auto-discovers any `Skill` subclass under `skills/builtin/` via
`pkgutil.iter_modules`, so the two new skill files self-register with no manual wiring.

## 4. Detailed design

### 4.1 Config flags (`config.py`)

Added near the existing MCP/search block (after `mcp_duckduckgo_enabled` / the Firecrawl flags):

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

**Decisions:**
- Default engine is `bing` (the upstream default, reachable in China) rather than `duckduckgo`.
- The gate is the single `mcp_open_websearch_enabled` flag — **no credential requirement**
  (unlike Firecrawl, which also needs `firecrawl_api_key`/`firecrawl_api_url`).
- Proxy settings are exposed because the primary use-case is restricted-region access.

### 4.2 MCP registration (`mcp/manager.py`)

Appended to `McpManager.start()`, after the Firecrawl block:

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

`_start_server` already wraps `client.connect` in try/except and logs a warning on failure, so
a missing Node runtime (or any startup error) just means the server is absent — the running
task is never broken. `MODE=stdio` is required so the server speaks stdio (not HTTP) to
`McpClient`. On Windows, `env = dict(os.environ)` already carries `SYSTEMROOT`, which the
upstream Windows config requires.

### 4.3 Proxy skill `open_websearch` (`skills/builtin/open_websearch_skill.py`)

A structural clone of `firecrawl_skill.py` / `duckduckgo_skill.py`: `tool` + `tool_args`
parameters, lazy `get_mcp_manager().get_client("open_websearch")`, forward via
`client.call_tool_sync`, join text parts, `success = not result.get("isError")`.

The one deviation from the Firecrawl clone: when the client is `None`, the message points the
agent at the setup skill (discoverability for the "teach how to configure" requirement):

```python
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
        return SkillResult(success=False, output=f"Open-WebSearch tool '{tool_name}' failed: {exc}")
    text_parts = [c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"]
    return SkillResult(success=not result.get("isError"), output="\n".join(text_parts))
```

**Description** (the `description` class attr) lists the six tools and the `search` args:

> Free keyless multi-engine web search via the Open-WebSearch MCP server (default off; run
> `open_websearch_setup` to enable). Tools: `search` (query, limit, engines[], searchMode ->
> ranked title/url/description/source/engine), `fetchWebContent` (url, maxChars -> page text),
> `fetchGithubReadme` (url -> README), `fetchCsdnArticle` (url), `fetchJuejinArticle` (url),
> `fetchLinuxDoArticle` (url). Engines: bing, baidu, brave, exa, duckduckgo, csdn, juejin,
> startpage, sogou.

`parameters` is identical to the Firecrawl/DuckDuckGo skills: `tool` (required string) +
`tool_args` (object, default `{}`).

### 4.4 Setup skill `open_websearch_setup` (`skills/builtin/open_websearch_setup_skill.py`)

No MCP dependency. `run()` returns `SkillResult(success=True, output=<guidance>)`. It performs
one cheap best-effort probe — `shutil.which("npx")` and `shutil.which("node")` — and inlines
the result. The guidance is ordered:

1. **What & why** — keyless multi-engine search; the go-to when DuckDuckGo is blocked in China.
2. **Prereq** — Node.js + npx (`node -v`, `npx -v`), with the detected presence inlined
   (e.g. `Detected: npx=found, node=found` or `npx=NOT FOUND`).
3. **Enable in this project** — set `MCP_OPEN_WEBSEARCH_ENABLED=true` in `.env` (plus optional
   `OPEN_WEBSEARCH_DEFAULT_ENGINE`, `OPEN_WEBSEARCH_ALLOWED_ENGINES`,
   `OPEN_WEBSEARCH_USE_PROXY`, `OPEN_WEBSEARCH_PROXY_URL`); restart the agent; then call the
   `open_websearch` skill with `{tool:"search", tool_args:{query:"...", limit:5}}`.
4. **Install the upstream agent skill (optional)** —
   `npx skills add https://github.com/Aas-ee/open-webSearch --skill open-websearch`.
5. **China proxy** — `OPEN_WEBSEARCH_USE_PROXY=true`,
   `OPEN_WEBSEARCH_PROXY_URL=http://127.0.0.1:7890`.

`parameters` is an empty object schema (`{"type": "object", "properties": {}}`) — the skill
takes no arguments. The probe is wrapped so any failure degrades to "unknown" rather than
raising (the skill must never fail).

**Description:**

> How to enable and configure the Open-WebSearch MCP server (keyless multi-engine web search).
> Returns step-by-step setup guidance: Node/npx prerequisites, the .env flags to set, the
> upstream `npx skills add` command, and proxy configuration for restricted regions. Takes no
> arguments.

### 4.5 Docs

**`.env.example`** — add after the Firecrawl/DuckDuckGo block, Chinese comments matching the
existing style:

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

**`CLAUDE.md`** — extend the **mcp/** bullet to describe Open-WebSearch as the second external
npx MCP server (after Firecrawl): keyless, multi-engine, default-off, launched via
`cmd /c npx -y open-websearch@latest` with `MODE=stdio` + engine/proxy env, proxied by the
`open_websearch` skill, and accompanied by the always-on `open_websearch_setup` guidance skill
(which embeds the `npx skills add` command). Note it complements DuckDuckGo (the keyless
default, often blocked in China) and Firecrawl (key-gated).

## 5. Error handling & degradation

- **No Node/npx runtime:** `_start_server` logs a warning, the server is absent. Calling the
  `open_websearch` skill returns the "not available → run setup" message. Nothing crashes.
- **Disabled (default):** the server is never started; the proxy skill returns the same
  pointer to the setup skill; the setup skill still works (it's pure guidance).
- **Tool/transport error mid-call:** caught, returned as a failed `SkillResult` string.
- **Setup-skill probe failure:** wrapped; degrades to "unknown" runtime status, still returns
  full guidance with `success=True`.
- **Rate limiting / engine HTML drift (upstream caveats):** surfaced as whatever the server
  returns; not specially handled (consistent with the other search skills).

## 6. Testing strategy

All tests mock the MCP manager / client — no real subprocess, no network.

| Test file | Cases |
|---|---|
| `tests/test_skills_open_websearch.py` | (a) `tool`/`tool_args` forwarded to `call_tool_sync`; output joins text parts; `success` follows `isError`. (b) client `None` ⇒ failure output mentions `open_websearch_setup`. (c) `call_tool_sync` raises ⇒ failed `SkillResult` with the error. |
| `tests/test_skills_open_websearch_setup.py` | (a) returns `success=True` and the guidance contains `MCP_OPEN_WEBSEARCH_ENABLED`, the `npx skills add https://github.com/Aas-ee/open-webSearch` command, and an engine name. (b) npx-detection branch: monkeypatch `shutil.which` to found / not-found, assert the inlined status reflects both. |
| `tests/test_mcp_manager.py` (extend) | (a) `mcp_open_websearch_enabled=False` ⇒ `open_websearch` not started. (b) `=True` ⇒ `_start_server` called once with a cmd containing `open-websearch@latest` and env `MODE=stdio`; engine/proxy env present when those settings are set. Follows the existing Firecrawl manager-test pattern (patch `_start_server`, drive `start()`). |
| config defaults | Assert `Settings().mcp_open_websearch_enabled is False` and `open_websearch_default_engine == "bing"` (added to the manager/config test file alongside the above). |

Run: `pytest tests/test_skills_open_websearch.py tests/test_skills_open_websearch_setup.py tests/test_mcp_manager.py -q`,
then `pytest -m "not integration" -q` for a full regression (expect only the documented
pre-existing env failures, zero new regressions).

## 7. File summary

| File | Action |
|---|---|
| `src/agent_controller/config.py` | modify — add 5 flags |
| `src/agent_controller/mcp/manager.py` | modify — add registration block |
| `src/agent_controller/skills/builtin/open_websearch_skill.py` | create — proxy skill |
| `src/agent_controller/skills/builtin/open_websearch_setup_skill.py` | create — setup/guidance skill |
| `.env.example` | modify — document 5 flags |
| `CLAUDE.md` | modify — document the server + skills |
| `tests/test_skills_open_websearch.py` | create |
| `tests/test_skills_open_websearch_setup.py` | create |
| `tests/test_mcp_manager.py` | modify — add registration + config-default tests |
