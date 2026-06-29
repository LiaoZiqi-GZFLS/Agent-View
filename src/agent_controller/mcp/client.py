"""MCP stdio client wrapper."""
import asyncio
import concurrent.futures
import logging
import threading
from contextlib import AsyncExitStack
from typing import Any, Dict, List, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger(__name__)


class McpClient:
    """A thin wrapper around the official MCP Python SDK stdio client.

    Each client owns a dedicated event-loop thread so all async operations
    (stdio transport, session calls) run on the same loop and in the same
    task. This lets synchronous callers such as ``Skill.run()`` invoke tools
    without worrying about whether an event loop is already running in the
    calling thread.
    """

    def __init__(self, name: str):
        self.name = name
        self.session: Optional[ClientSession] = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._queue: asyncio.Queue = asyncio.Queue()
        self._runner = asyncio.run_coroutine_threadsafe(self._run_loop(), self._loop)

    async def _run_loop(self) -> None:
        """Process commands on the dedicated loop; owns the AsyncExitStack."""
        exit_stack = AsyncExitStack()
        try:
            while True:
                item = await self._queue.get()
                if item is None:
                    break
                future, op, args = item
                try:
                    if op == "connect":
                        cmd = args["cmd"]
                        params = StdioServerParameters(
                            command=cmd[0], args=cmd[1:], env=args.get("env")
                        )
                        streams = await exit_stack.enter_async_context(stdio_client(params))
                        read, write = streams
                        self.session = await exit_stack.enter_async_context(
                            ClientSession(read, write)
                        )
                        await self.session.initialize()
                        future.set_result(None)
                    elif op == "list_tools":
                        tools = await self.session.list_tools()
                        future.set_result([t.model_dump() for t in tools.tools])
                    elif op == "call_tool":
                        result = await self.session.call_tool(args["tool"], args["args"])
                        future.set_result(
                            {
                                "content": [c.model_dump() for c in result.content],
                                "isError": result.isError,
                            }
                        )
                except Exception as exc:  # noqa: BLE001
                    future.set_exception(exc)
        finally:
            try:
                await exit_stack.aclose()
            except asyncio.CancelledError:
                pass
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error closing MCP client '%s': %s", self.name, exc)

    def _submit(self, op: str, args: Dict[str, Any]) -> concurrent.futures.Future:
        future: concurrent.futures.Future = concurrent.futures.Future()
        self._loop.call_soon_threadsafe(self._queue.put_nowait, (future, op, args))
        return future

    async def connect(self, cmd: List[str], env: Optional[Dict[str, str]] = None) -> None:
        await asyncio.wrap_future(self._submit("connect", {"cmd": cmd, "env": env}))

    def call_tool_sync(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Call a tool synchronously from any thread/event-loop context."""
        return self._submit("call_tool", {"tool": tool_name, "args": args}).result()

    async def list_tools(self) -> List[Dict[str, Any]]:
        return await asyncio.wrap_future(self._submit("list_tools", {}))

    async def call_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        # Kept async for callers already running on this client's loop; external
        # callers should use call_tool_sync.
        return await asyncio.wrap_future(
            self._submit("call_tool", {"tool": tool_name, "args": args})
        )

    async def close(self) -> None:
        if self._runner.done():
            return
        self._loop.call_soon_threadsafe(self._queue.put_nowait, None)
        try:
            await asyncio.wrap_future(self._runner)
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001
            logger.warning("Error stopping MCP client '%s': %s", self.name, exc)
            raise
        finally:
            self.session = None
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5)
