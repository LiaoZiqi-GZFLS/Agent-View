"""Tests for the DuckDuckGo MCP server."""
import sys
from contextlib import contextmanager
from unittest.mock import Mock, patch

import pytest

from agent_controller.mcp.client import McpClient
from agent_controller.mcp.servers import duckduckgo_server
from agent_controller.mcp.servers.duckduckgo_server import _fetch_content, _search


@pytest.fixture
def duckduckgo_server_cmd():
    return [sys.executable, "-m", "agent_controller.mcp.servers.duckduckgo_server"]


def test_search_formats_results():
    mock_results = [
        {"title": "Asyncio Guide", "href": "https://a.example", "body": "intro to async"},
        {"title": "Await Basics", "href": "https://b.example", "body": "await keyword"},
    ]
    mock_ddgs = Mock()
    mock_ddgs.return_value.text.return_value = mock_results
    with patch.object(duckduckgo_server, "DDGS", mock_ddgs):
        text = _search("python asyncio", 5)

    assert "1. Asyncio Guide" in text
    assert "https://a.example" in text
    assert "2. Await Basics" in text
    assert "https://b.example" in text
    mock_ddgs.return_value.text.assert_called_once_with("python asyncio", max_results=5)


def test_search_no_results():
    mock_ddgs = Mock()
    mock_ddgs.return_value.text.return_value = []
    with patch.object(duckduckgo_server, "DDGS", mock_ddgs):
        text = _search("nonexistent-xyz", 5)

    assert "No results found" in text


def test_search_library_missing():
    with patch.object(duckduckgo_server, "DDGS", None):
        text = _search("anything", 5)

    assert "ddgs library not installed" in text


def test_fetch_content_strips_html():
    html_body = b"<html><body><script>var x=1;</script><p>Hello&nbsp;World</p></body></html>"

    @contextmanager
    def mock_urlopen(req, timeout=None):
        resp = Mock()
        resp.read.return_value = html_body
        yield resp

    with patch(
        "agent_controller.mcp.servers.duckduckgo_server.urllib.request.urlopen",
        mock_urlopen,
    ):
        text = _fetch_content("https://example.com", 8000)

    assert text == "Hello World"


def test_fetch_content_truncates():
    html_body = ("<p>" + ("word " * 1000) + "</p>").encode("utf-8")

    @contextmanager
    def mock_urlopen(req, timeout=None):
        resp = Mock()
        resp.read.return_value = html_body
        yield resp

    with patch(
        "agent_controller.mcp.servers.duckduckgo_server.urllib.request.urlopen",
        mock_urlopen,
    ):
        text = _fetch_content("https://example.com", 50)

    assert text.endswith("… [truncated]")
    assert len(text) <= 50 + len("… [truncated]")


@pytest.mark.asyncio
async def test_duckduckgo_server_lists_tools(duckduckgo_server_cmd):
    client = McpClient("duckduckgo")
    await client.connect(duckduckgo_server_cmd)
    try:
        tools = await client.list_tools()
        names = [t["name"] for t in tools]
        assert "duckduckgo_search" in names
        assert "duckduckgo_fetch_content" in names
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_duckduckgo_server_unknown_tool(duckduckgo_server_cmd):
    client = McpClient("duckduckgo")
    await client.connect(duckduckgo_server_cmd)
    try:
        result = await client.call_tool("duckduckgo_unknown_tool", {})
        assert "Unknown tool" in result["content"][0]["text"]
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_duckduckgo_server_search_live(duckduckgo_server_cmd):
    """Live test against DuckDuckGo (no API key)."""
    client = McpClient("duckduckgo")
    await client.connect(duckduckgo_server_cmd)
    try:
        result = await client.call_tool(
            "duckduckgo_search",
            {"query": "python asyncio tutorial", "max_results": 3},
        )
        assert result["isError"] is False
        text = result["content"][0]["text"]
        assert len(text) > 0
    finally:
        await client.close()
