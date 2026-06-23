import sys

import pytest

from agent_controller.mcp.client import McpClient


@pytest.fixture
def uia_server_cmd():
    return [sys.executable, "-m", "agent_controller.mcp.servers.uia_server"]


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "win32", reason="UIA only on Windows")
@pytest.mark.asyncio
async def test_uia_server_tools_list(uia_server_cmd):
    client = McpClient("uia")
    await client.connect(uia_server_cmd)
    try:
        tools = await client.list_tools()
        names = [t["name"] for t in tools]
        expected = [
            "uia_dump_tree",
            "uia_click",
            "uia_type",
            "uia_get_value",
            "uia_set_value",
            "uia_select",
            "uia_expand",
            "uia_send_keys",
        ]
        for name in expected:
            assert name in names, f"Missing tool: {name}"
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "win32", reason="UIA only on Windows")
@pytest.mark.asyncio
async def test_uia_server_dump_tree(uia_server_cmd):
    client = McpClient("uia")
    await client.connect(uia_server_cmd)
    try:
        result = await client.call_tool("uia_dump_tree", {})
        assert result["isError"] is False, result["content"][0]["text"]
        assert "window" in result["content"][0]["text"].lower()
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "win32", reason="UIA only on Windows")
@pytest.mark.asyncio
async def test_uia_server_dump_tree_with_max_depth(uia_server_cmd):
    client = McpClient("uia")
    await client.connect(uia_server_cmd)
    try:
        result = await client.call_tool("uia_dump_tree", {"max_depth": 2})
        assert result["isError"] is False, result["content"][0]["text"]
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "win32", reason="UIA only on Windows")
@pytest.mark.asyncio
async def test_uia_server_click_missing_element(uia_server_cmd):
    client = McpClient("uia")
    await client.connect(uia_server_cmd)
    try:
        result = await client.call_tool("uia_click", {"element_id": "nonexistent123"})
        assert "not found" in result["content"][0]["text"].lower()
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "win32", reason="UIA only on Windows")
@pytest.mark.asyncio
async def test_uia_server_send_keys(uia_server_cmd):
    client = McpClient("uia")
    await client.connect(uia_server_cmd)
    try:
        result = await client.call_tool("uia_send_keys", {"keys": "{ESC}"})
        assert result["isError"] is False, result["content"][0]["text"]
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "win32", reason="UIA only on Windows")
@pytest.mark.asyncio
async def test_uia_server_unknown_tool(uia_server_cmd):
    client = McpClient("uia")
    await client.connect(uia_server_cmd)
    try:
        result = await client.call_tool("uia_unknown_tool", {})
        assert "unknown tool" in result["content"][0]["text"].lower()
    finally:
        await client.close()


def test_uia_server_imports_conditionally():
    """Non-integration test: verify the module can be imported without uiautomation on non-Windows."""
    # This test just verifies the module exists and the server object is defined.
    from agent_controller.mcp.servers import uia_server as uia_mod

    assert hasattr(uia_mod, "server")
