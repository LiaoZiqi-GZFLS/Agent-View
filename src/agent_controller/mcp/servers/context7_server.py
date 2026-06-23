"""Context7 MCP server exposing documentation retrieval tools.

Uses Context7's public REST API (https://context7.com/api/v1). API key is
optional: set CONTEXT7_API_KEY for higher rate limits; otherwise anonymous
IP-based limits apply.
"""
import asyncio
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

server = Server("agent-controller-context7")

_BASE_URL = "https://context7.com/api/v1"
_CONTEXT7_API_KEY = os.environ.get("CONTEXT7_API_KEY")


def _build_headers() -> Dict[str, str]:
    headers = {"Accept": "application/json"}
    if _CONTEXT7_API_KEY:
        headers["Authorization"] = f"Bearer {_CONTEXT7_API_KEY}"
    return headers


def _resolve_library(library_name: str, query: str) -> str:
    params = {"q": library_name, "query": query}
    query_str = urllib.parse.urlencode(params)
    url = f"{_BASE_URL}/search?{query_str}"
    req = urllib.request.Request(url, headers=_build_headers(), method="GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    results = data.get("results", []) if isinstance(data, dict) else []
    if not results:
        return "No matching libraries found."

    lines = []
    for r in results:
        lines.append(
            f"- {r.get('title', 'Unknown')} ({r.get('id', 'N/A')})\n"
            f"  Description: {r.get('description', 'N/A')}\n"
            f"  Snippets: {r.get('totalSnippets', 'N/A')}\n"
            f"  Trust Score: {r.get('trustScore', 'N/A')}\n"
            f"  Benchmark Score: {r.get('benchmarkScore', 'N/A')}"
        )
    return "\n".join(lines)


def _query_docs(library_id: str, query: str, tokens: int | None = None) -> str:
    params: Dict[str, str] = {"query": query}
    if tokens is not None:
        params["tokens"] = str(tokens)
    query_str = urllib.parse.urlencode(params)
    url = f"{_BASE_URL}/{library_id}?{query_str}"
    req = urllib.request.Request(
        url,
        headers={"Accept": "text/plain,application/json,*/*"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8")


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="context7_resolve_library",
            description=(
                "Search Context7 for a library by name and query. "
                "Returns matching libraries with IDs, descriptions, and scores."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "library_name": {
                        "type": "string",
                        "description": "Name of the library to search for (e.g., 'react', 'fastapi')",
                    },
                    "query": {
                        "type": "string",
                        "description": "Additional query context to refine the search",
                    },
                },
                "required": ["library_name", "query"],
            },
        ),
        Tool(
            name="context7_query_docs",
            description=(
                "Query Context7 documentation for a specific library ID. "
                "Returns markdown documentation with code examples."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "library_id": {
                        "type": "string",
                        "description": "Context7-compatible library ID (e.g., '/vercel/next.js')",
                    },
                    "query": {
                        "type": "string",
                        "description": "Specific question or topic to query within the library docs",
                    },
                    "tokens": {
                        "type": "integer",
                        "description": "Optional max tokens for the response",
                    },
                },
                "required": ["library_id", "query"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: Dict[str, Any]):
    try:
        if name == "context7_resolve_library":
            result = await asyncio.to_thread(
                _resolve_library,
                arguments["library_name"],
                arguments["query"],
            )
            return [TextContent(type="text", text=result)]
        if name == "context7_query_docs":
            result = await asyncio.to_thread(
                _query_docs,
                arguments["library_id"],
                arguments["query"],
                arguments.get("tokens"),
            )
            return [TextContent(type="text", text=result)]
        raise RuntimeError(f"Unknown tool: {name}")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        return [TextContent(type="text", text=f"Error: Context7 API returned {exc.code}: {body}")]
    except Exception as exc:  # noqa: BLE001
        return [TextContent(type="text", text=f"Error: {exc}")]


async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
