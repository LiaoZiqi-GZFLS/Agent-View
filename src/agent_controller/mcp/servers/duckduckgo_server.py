"""DuckDuckGo MCP server exposing keyless web search and page-text fetch.

Uses the ``ddgs`` library (the renamed ``duckduckgo_search``) for metasearch,
so no API key is required. Mirrors the self-written Context7 server structure.
"""
import asyncio
import html
import re
import urllib.request
from typing import Any, Dict

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

try:
    from ddgs import DDGS
except ImportError:  # pragma: no cover - legacy package name
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None

server = Server("agent-controller-duckduckgo")

_USER_AGENT = "Mozilla/5.0 (compatible; AgentController/1.0)"


def _search(query: str, max_results: int) -> str:
    if DDGS is None:
        return "ddgs library not installed; pip install ddgs"
    results = DDGS().text(query, max_results=max_results)
    if not results:
        return f"No results found for: {query}"
    blocks = []
    for i, r in enumerate(results, start=1):
        title = r.get("title", "")
        href = r.get("href", "")
        body = r.get("body", "")
        blocks.append(f"{i}. {title}\n   {href}\n   {body}")
    return "\n\n".join(blocks)


def _fetch_content(url: str, max_chars: int) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    # Drop script/style blocks, strip remaining tags, unescape entities,
    # then collapse whitespace — stdlib only, no bs4 dependency.
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "… [truncated]"
    return text


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="duckduckgo_search",
            description=(
                "Search the web via DuckDuckGo (no API key). "
                "Returns a ranked list of title/URL/snippet."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return",
                        "default": 10,
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="duckduckgo_fetch_content",
            description=(
                "Fetch a web page and return its main text content as plain text."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "URL of the page to fetch",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum number of characters to return",
                        "default": 8000,
                    },
                },
                "required": ["url"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: Dict[str, Any]):
    try:
        if name == "duckduckgo_search":
            text = await asyncio.to_thread(
                _search,
                arguments["query"],
                arguments.get("max_results", 10),
            )
        elif name == "duckduckgo_fetch_content":
            text = await asyncio.to_thread(
                _fetch_content,
                arguments["url"],
                arguments.get("max_chars", 8000),
            )
        else:
            text = f"Unknown tool: {name}"
        return [TextContent(type="text", text=text)]
    except Exception as exc:  # noqa: BLE001
        return [TextContent(type="text", text=f"DuckDuckGo tool '{name}' error: {exc}")]


async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
