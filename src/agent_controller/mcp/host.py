"""Expose Agent-Controller tools as an MCP server via stdio."""
import asyncio
from typing import Any, Dict, List

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from agent_controller.agent.tools import (
    CheckpointTool,
    ClickTool,
    CodeTool,
    DragTool,
    LaunchAppTool,
    LongPressTool,
    LookTool,
    PressTool,
    RecallTool,
    RestoreTool,
    RunTestsTool,
    ReadFileTool,
    ScrollTool,
    ShellTool,
    SkillTool,
    ScreenshotTool,
    TypeTool,
    WriteFileTool,
)
from agent_controller.config import settings
from agent_controller.mcp.manager import McpManager

server = Server("agent-controller")

_TOOL_MAP: Dict[str, Any] = {
    "recall": RecallTool(),
    "screenshot": ScreenshotTool(),
    "click": ClickTool(),
    "drag": DragTool(),
    "scroll": ScrollTool(),
    "long_press": LongPressTool(),
    "type": TypeTool(),
    "press": PressTool(),
    "launch_app": LaunchAppTool(),
    "look": LookTool(),
    "checkpoint": CheckpointTool(),
    "restore": RestoreTool(),
    "code": CodeTool(),
    "shell": ShellTool(),
    "read_file": ReadFileTool(),
    "write_file": WriteFileTool(),
    "run_tests": RunTestsTool(),
    "skill": SkillTool(),
}


def _build_input_schema(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Wrap smolagents Tool.inputs into a JSON Schema object."""
    return {
        "type": "object",
        "properties": inputs,
    }


@server.list_tools()
async def list_tools() -> List[Tool]:
    return [
        Tool(
            name=name,
            description=tool.description,
            inputSchema=_build_input_schema(tool.inputs),
        )
        for name, tool in _TOOL_MAP.items()
    ]


@server.call_tool()
async def call_tool(name: str, arguments: Dict[str, Any]):
    tool = _TOOL_MAP.get(name)
    if tool is None:
        return [TextContent(type="text", text=f"Unknown tool: {name}")]
    try:
        result = await asyncio.to_thread(tool.forward, **arguments)
        if isinstance(result, str):
            return [TextContent(type="text", text=result)]
        return [TextContent(type="text", text=str(result))]
    except Exception as exc:  # noqa: BLE001
        return [TextContent(type="text", text=f"Error: {exc}")]


async def main():
    manager = McpManager()
    if settings.mcp_host_enabled:
        await manager.start()
    try:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
    finally:
        if settings.mcp_host_enabled:
            await manager.stop()


if __name__ == "__main__":
    asyncio.run(main())
