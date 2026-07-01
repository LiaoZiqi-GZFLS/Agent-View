# CONTROLLER.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

通用 AI 桌面操控 SDK。通过 OCR + 视觉元素检测把屏幕画面转换成**文本大模型能直接理解并操作**的结构化表示，从而仅用文字大模型完成大部分桌面操作，仅在需要理解图片内容时才使用多模态大模型。

## Commands

```bash
pip install -e .                       # 仅核心依赖
pip install -e ".[dev]"                # 开发测试完整依赖
pip install -e ".[all-cpu]"            # CPU 运行完整依赖
pip install -e ".[all-gpu]"            # GPU 运行完整依赖（需 CUDA）
pytest -q                              # 运行测试
```

## Bundling

For self-contained Windows distribution run:

```bash
python scripts/build_bundle.py --profile cpu --output dist
python scripts/build_bundle.py --profile gpu --output dist
```

The script requires Windows, `conda`, and `conda-pack` at build time. It produces a
conda-pack relocatable zip with embedded Node, pre-warmed npm cache for external
MCP servers, and (by default) Florence-2 caption weights. The CPU profile omits
OmniParser detection weights; the GPU profile includes both detection and caption
weights and bundles local vision-server binaries by default. Use `--skip-vision`
to omit the vision binaries, or pass `--no-caption` to skip the Florence-2
weights. Captioning uses an isolated `env-caption/` venv to keep
`transformers==4.49` separate from the main environment.

## Architecture

Key modules:

- `agent_controller`
- `agent_controller.action`
- `agent_controller.action.executor`
- `agent_controller.action.retry`
- `agent_controller.action.scaling`
- `agent_controller.agent`
- `agent_controller.agent.tools`
- `agent_controller.agent.verify`
- `agent_controller.cli`
- `agent_controller.code`
- `agent_controller.code.files`
- `agent_controller.code.sandbox`
- `agent_controller.code.tests`
- `agent_controller.config`
- `agent_controller.mcp`
- `agent_controller.mcp.client`
- `agent_controller.mcp.host`
- `agent_controller.mcp.manager`
- `agent_controller.mcp.servers`
- `agent_controller.mcp.servers.context7_server`
- `agent_controller.mcp.servers.playwright_server`
- `agent_controller.mcp.servers.uia_server`
- `agent_controller.memory`
- `agent_controller.memory.models`
- `agent_controller.memory.recall`
- `agent_controller.memory.recorder`
- `agent_controller.memory.runner`
- `agent_controller.memory.similarity`
- `agent_controller.memory.store`
- `agent_controller.perception`

## Web search skills

The agent reaches the web through skills (invoke via the `skill` tool). Pick by reachability and whether a key/runtime is available:

- **`duckduckgo`** — keyless DuckDuckGo search, **default on** (no setup). Tools: `duckduckgo_search` (query → ranked title/URL/snippet) and `duckduckgo_fetch_content` (URL → page text). First choice when DuckDuckGo is reachable.
- **`open_websearch`** — keyless **multi-engine** search (bing/baidu/brave/exa/duckduckgo/csdn/juejin/startpage/sogou), **default off** (needs a Node/npx runtime). The China-viable fallback when DuckDuckGo is blocked. Tools: `search`, `fetchWebContent`, `fetchGithubReadme`, `fetchCsdnArticle`, `fetchJuejinArticle`, `fetchLinuxDoArticle`. Enable with `MCP_OPEN_WEBSEARCH_ENABLED=true`.
- **`open_websearch_setup`** — always-on guidance skill (no MCP/runtime needed). Returns step-by-step setup for `open_websearch`: Node/npx prerequisites, the `.env` flags, the `npx skills add …` command, and proxy config for restricted regions. Call this when `open_websearch` reports it is unavailable.
- **`firecrawl`** — key-gated web scraping/search, **default off** (needs `FIRECRAWL_API_KEY` or self-hosted `FIRECRAWL_API_URL`). Tools: `firecrawl_scrape`/`search`/`map`/`extract`/`crawl`/`check_crawl_status`.

A zero-dependency `ScrapeTool` stays the always-available fallback for fetching a single known URL (private-network blocked).

## Testing notes

- Run `pytest -q` to execute the test suite.
