"""MCP stdio client wrapper."""
import asyncio
import logging
import threading
from contextlib import AsyncExitStack
from typing import Any, Dict, List, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger(__name__)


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

    def call_tool_sync(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Call a tool synchronously from any thread/event-loop context.

        Runs the async call in a dedicated thread so ``asyncio.run()`` always
        has a fresh event loop, avoiding "cannot be called from a running event
        loop" errors when invoked from async contexts like the MCP host.
        """
        result_container: Dict[str, Any] = {}

        def _target():
            try:
                result_container["result"] = asyncio.run(self.call_tool(tool_name, args))
            except BaseException as exc:  # noqa: BLE001
                result_container["exception"] = exc

        t = threading.Thread(target=_target)
        t.start()
        t.join()
        if "exception" in result_container:
            raise result_container["exception"]
        return result_container["result"]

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
        try:
            await self._exit_stack.aclose()
        except asyncio.CancelledError:
            # stdio_client cleanup may raise CancelledError during process
            # termination; swallow it to avoid masking the real task result.
            pass
        except Exception as exc:  # noqa: BLE001
            logger.warning("Error closing MCP client '%s': %s", self.name, exc)
            raise
        finally:
            self.session = None
