import sys
from unittest.mock import AsyncMock, patch

import pytest

from agent_controller.mcp.manager import McpManager


@pytest.mark.asyncio
async def test_manager_starts_playwright_client():
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        with patch("agent_controller.mcp.manager.settings.mcp_playwright_enabled", True):
            with patch("agent_controller.mcp.manager.settings.mcp_uia_enabled", False):
                await manager.start()
    assert "playwright" in manager._servers
    assert "uia" not in manager._servers
    await manager.stop()
    mock_client.close.assert_called_once()


@pytest.mark.asyncio
async def test_manager_skips_uia_on_non_windows():
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        with patch("agent_controller.mcp.manager.settings.mcp_playwright_enabled", False):
            with patch("agent_controller.mcp.manager.settings.mcp_uia_enabled", True):
                with patch("agent_controller.mcp.manager.sys.platform", "linux"):
                    await manager.start()
    assert "uia" not in manager._servers
    await manager.stop()
