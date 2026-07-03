"""Backward-compatible MCP entry point.

New code should use ``agent_controller.services.perception_ocr.mcp_server``.
This module re-exports the new server so existing ``mcp.manager`` wiring keeps
working without changes.
"""
import asyncio

from agent_controller.services.perception_ocr.mcp_server import (
    call_tool,
    list_tools,
    main,
    server,
)

__all__ = ["server", "list_tools", "call_tool", "main"]

if __name__ == "__main__":
    asyncio.run(main())
