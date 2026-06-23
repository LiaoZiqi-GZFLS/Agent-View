"""Tests for Context7 MCP server."""
import json
import sys
from contextlib import contextmanager
from io import BytesIO
from unittest.mock import Mock, patch

import pytest

from agent_controller.mcp.client import McpClient
from agent_controller.mcp.servers.context7_server import _query_docs, _resolve_library


@pytest.fixture
def context7_server_cmd():
    return [sys.executable, "-m", "agent_controller.mcp.servers.context7_server"]


@pytest.mark.asyncio
async def test_context7_server_lists_tools(context7_server_cmd):
    client = McpClient("context7")
    await client.connect(context7_server_cmd)
    try:
        tools = await client.list_tools()
        names = [t["name"] for t in tools]
        assert "context7_resolve_library" in names
        assert "context7_query_docs" in names
    finally:
        await client.close()


def test_resolve_library_formats_results():
    mock_response = {
        "results": [
            {
                "id": "/psf/requests",
                "title": "Requests",
                "description": "Python HTTP library",
                "totalSnippets": 648,
                "trustScore": 9.5,
                "benchmarkScore": 88.04,
            }
        ]
    }

    def mock_urlopen(req, timeout=None):
        return BytesIO(json.dumps(mock_response).encode("utf-8"))

    with patch("agent_controller.mcp.servers.context7_server.urllib.request.urlopen", mock_urlopen):
        text = _resolve_library("requests", "python http")

    assert "Requests" in text
    assert "/psf/requests" in text
    assert "Python HTTP library" in text
    assert "648" in text


def test_resolve_library_no_results():
    def mock_urlopen(req, timeout=None):
        return BytesIO(json.dumps({"results": []}).encode("utf-8"))

    with patch("agent_controller.mcp.servers.context7_server.urllib.request.urlopen", mock_urlopen):
        text = _resolve_library("nonexistent-xyz", "query")

    assert "No matching libraries found" in text


def test_query_docs_returns_markdown():
    mock_response = "### Setup\n\nInstall with pip."

    @contextmanager
    def mock_urlopen(req, timeout=None):
        resp = Mock()
        resp.read.return_value = mock_response.encode("utf-8")
        yield resp

    with patch("agent_controller.mcp.servers.context7_server.urllib.request.urlopen", mock_urlopen):
        text = _query_docs("/psf/requests", "install", tokens=500)

    assert "### Setup" in text


@pytest.mark.asyncio
async def test_context7_server_unknown_tool(context7_server_cmd):
    client = McpClient("context7")
    await client.connect(context7_server_cmd)
    try:
        result = await client.call_tool("context7_unknown_tool", {})
        assert "Unknown tool" in result["content"][0]["text"]
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_context7_server_resolve_library_live(context7_server_cmd):
    """Live test against Context7 anonymous API."""
    client = McpClient("context7")
    await client.connect(context7_server_cmd)
    try:
        result = await client.call_tool(
            "context7_resolve_library",
            {"library_name": "requests", "query": "python http"},
        )
        assert result["isError"] is False
        text = result["content"][0]["text"]
        assert "Requests" in text or "requests" in text.lower()
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_context7_server_query_docs_live(context7_server_cmd):
    """Live test against Context7 anonymous API."""
    client = McpClient("context7")
    await client.connect(context7_server_cmd)
    try:
        result = await client.call_tool(
            "context7_query_docs",
            {
                "library_id": "/psf/requests",
                "query": "how to send GET request",
                "tokens": 500,
            },
        )
        assert result["isError"] is False
        text = result["content"][0]["text"]
        assert len(text) > 0
    finally:
        await client.close()
