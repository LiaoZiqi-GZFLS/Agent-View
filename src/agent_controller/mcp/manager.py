"""Lifecycle manager for built-in MCP servers."""
import asyncio
import logging
import sys
from typing import Dict, Optional

from agent_controller.config import settings
from agent_controller.mcp.client import McpClient

logger = logging.getLogger(__name__)


class McpManager:
    """Start, keep alive, and stop built-in MCP servers via stdio."""

    def __init__(self):
        self._servers: Dict[str, McpClient] = {}

    async def start(self) -> None:
        if settings.mcp_playwright_enabled:
            await self._start_server(
                "playwright",
                [sys.executable, "-m", "agent_controller.mcp.servers.playwright_server"],
            )
        if settings.mcp_uia_enabled and sys.platform == "win32":
            await self._start_server(
                "uia",
                [sys.executable, "-m", "agent_controller.mcp.servers.uia_server"],
            )
        if settings.mcp_context7_enabled:
            await self._start_server(
                "context7",
                [sys.executable, "-m", "agent_controller.mcp.servers.context7_server"],
            )

    async def _start_server(self, name: str, cmd: list) -> None:
        client = McpClient(name)
        try:
            await client.connect(cmd)
            self._servers[name] = client
            logger.info("MCP server '%s' started", name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to start MCP server '%s': %s", name, exc)

    def get_client(self, name: str) -> Optional[McpClient]:
        return self._servers.get(name)

    async def stop(self) -> None:
        for name, client in list(self._servers.items()):
            try:
                await client.close()
                logger.info("MCP server '%s' stopped", name)
            except asyncio.CancelledError:
                # Process cleanup may raise CancelledError; swallow to keep
                # shutdown best-effort.
                pass
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error stopping MCP server '%s': %s", name, exc)
        self._servers.clear()
