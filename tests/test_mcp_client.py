import asyncio
import sys

import pytest

from agent_controller.mcp.client import McpClient


@pytest.fixture
def echo_server_script(tmp_path):
    script = tmp_path / "echo_server.py"
    script.write_text(
        'import json\n'
        'import sys\n'
        '\n'
        '# Minimal MCP echo server for testing\n'
        'while True:\n'
        '    line = sys.stdin.readline()\n'
        '    if not line:\n'
        '        break\n'
        '    msg = json.loads(line)\n'
        '    method = msg.get("method")\n'
        '    msg_id = msg.get("id")\n'
        '    # Handle notifications (no id)\n'
        '    if msg_id is None:\n'
        '        continue\n'
        '    if method == "initialize":\n'
        '        response = {"jsonrpc": "2.0", "id": msg_id, "result": {"protocolVersion": "2024-11-05", "capabilities": {}, "serverInfo": {"name": "echo", "version": "1.0"}}}\n'
        '    elif method == "tools/list":\n'
        '        response = {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": [{"name": "echo", "description": "echo", "inputSchema": {"type": "object"}}]}}\n'
        '    elif method == "tools/call":\n'
        '        response = {"jsonrpc": "2.0", "id": msg_id, "result": {"content": [{"type": "text", "text": "ok"}], "isError": False}}\n'
        '    else:\n'
        '        response = {"jsonrpc": "2.0", "id": msg_id, "result": {}}\n'
        '    sys.stdout.write(json.dumps(response) + "\\n")\n'
        '    sys.stdout.flush()\n',
        encoding="utf-8",
    )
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
