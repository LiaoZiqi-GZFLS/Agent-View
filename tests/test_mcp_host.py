import json
import subprocess
import sys


def test_mcp_host_lists_tools():
    """Start the MCP host as subprocess and verify it exposes tools via stdio."""
    init_request = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1.0"},
        },
    })
    tools_request = json.dumps({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": {},
    })
    # MCP stdio sends newline-delimited JSON messages
    stdin_input = init_request + "\n" + tools_request + "\n"

    proc = subprocess.run(
        [sys.executable, "-m", "agent_controller.mcp.host"],
        input=stdin_input,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
    )
    # The host may fail to start if imports are missing; assert on returncode
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    # Look for "screenshot" in the combined output (stdout or stderr)
    combined = proc.stdout + proc.stderr
    assert "screenshot" in combined, f"Expected 'screenshot' in output, got stdout={proc.stdout!r} stderr={proc.stderr!r}"
