"""MCP client/server lifecycle."""
from typing import Optional

from agent_controller.mcp.client import McpClient
from agent_controller.mcp.manager import McpManager

__all__ = ["McpClient", "McpManager", "get_mcp_manager", "set_mcp_manager"]

_manager: Optional[McpManager] = None


def get_mcp_manager() -> McpManager:
    """Return the global MCP manager, creating it on first call."""
    global _manager
    if _manager is None:
        _manager = McpManager()
    return _manager


def set_mcp_manager(manager: McpManager) -> None:
    """Replace the global MCP manager (useful for tests / alternate hosts)."""
    global _manager
    _manager = manager
