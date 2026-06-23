"""Standalone entrypoint to run Agent-Controller as an MCP host."""
import asyncio
from agent_controller.mcp.host import main

if __name__ == "__main__":
    asyncio.run(main())
