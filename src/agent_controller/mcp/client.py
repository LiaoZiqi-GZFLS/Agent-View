"""MCP stdio client wrapper."""
import asyncio
from contextlib import AsyncExitStack
from typing import Any, Dict, List, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class McpClient:
    """A thin wrapper around the official MCP Python SDK stdio client."""

    def __init__(self, name: str):
        self.name = name
        self.session: Optional[ClientSession] = None
        self._exit_stack = AsyncExitStack()

    async def connect(self, cmd: List[str]) -> None:
        params = StdioServerParameters(command=cmd[0], args=cmd[1:])
        streams = await self._exit_stack.enter_async_context(stdio_client(params))
        read, write = streams
        self.session = await self._exit_stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()

    async def list_tools(self) -> List[Dict[str, Any]]:
        if self.session is None:
            raise RuntimeError(f"MCP client '{self.name}' is not connected")
        tools = await self.session.list_tools()
        return [t.model_dump() for t in tools.tools]

    async def call_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if self.session is None:
            raise RuntimeError(f"MCP client '{self.name}' is not connected")
        result = await self.session.call_tool(tool_name, args)
        return {
            "content": [c.model_dump() for c in result.content],
            "isError": result.isError,
        }

    async def close(self) -> None:
        await self._exit_stack.aclose()
        self.session = None
