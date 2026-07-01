import sys
from unittest.mock import AsyncMock, patch

import pytest

from agent_controller.mcp.manager import McpManager, OPEN_WEBSEARCH_VERSION


@pytest.mark.asyncio
async def test_manager_starts_playwright_client():
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        with patch("agent_controller.mcp.manager.settings.mcp_playwright_enabled", True):
            with patch("agent_controller.mcp.manager.settings.mcp_uia_enabled", False):
                with patch("agent_controller.mcp.manager.settings.mcp_context7_enabled", False):
                    with patch("agent_controller.mcp.manager.settings.mcp_duckduckgo_enabled", False):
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
                with patch("agent_controller.mcp.manager.settings.mcp_context7_enabled", False):
                    with patch("agent_controller.mcp.manager.settings.mcp_duckduckgo_enabled", False):
                        with patch("agent_controller.mcp.manager.sys.platform", "linux"):
                            await manager.start()
    assert "uia" not in manager._servers
    await manager.stop()


@pytest.mark.asyncio
async def test_manager_starts_context7_client():
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        with patch("agent_controller.mcp.manager.settings.mcp_playwright_enabled", False):
            with patch("agent_controller.mcp.manager.settings.mcp_uia_enabled", False):
                with patch("agent_controller.mcp.manager.settings.mcp_context7_enabled", True):
                    with patch("agent_controller.mcp.manager.settings.mcp_duckduckgo_enabled", False):
                        await manager.start()
    assert "context7" in manager._servers
    assert "playwright" not in manager._servers
    await manager.stop()
    mock_client.close.assert_called_once()


@pytest.mark.asyncio
async def test_manager_starts_duckduckgo_client():
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        with patch("agent_controller.mcp.manager.settings.mcp_playwright_enabled", False):
            with patch("agent_controller.mcp.manager.settings.mcp_uia_enabled", False):
                with patch("agent_controller.mcp.manager.settings.mcp_context7_enabled", False):
                    with patch("agent_controller.mcp.manager.settings.mcp_duckduckgo_enabled", True):
                        await manager.start()
    assert "duckduckgo" in manager._servers
    cmd = mock_client.connect.await_args.args[0]
    assert cmd[-1].endswith("duckduckgo_server")
    await manager.stop()
    mock_client.close.assert_called_once()


def test_open_websearch_config_defaults():
    from agent_controller.config import Settings
    s = Settings()
    assert s.mcp_open_websearch_enabled is False
    assert s.open_websearch_default_engine == "bing"
    assert s.open_websearch_allowed_engines == ""
    assert s.open_websearch_use_proxy is False
    assert s.open_websearch_proxy_url == ""


@pytest.mark.asyncio
async def test_manager_skips_open_websearch_when_disabled():
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        with patch("agent_controller.mcp.manager.settings.mcp_playwright_enabled", False):
            with patch("agent_controller.mcp.manager.settings.mcp_uia_enabled", False):
                with patch("agent_controller.mcp.manager.settings.mcp_context7_enabled", False):
                    with patch("agent_controller.mcp.manager.settings.mcp_duckduckgo_enabled", False):
                        with patch("agent_controller.mcp.manager.settings.mcp_open_websearch_enabled", False):
                            await manager.start()
    assert "open_websearch" not in manager._servers
    await manager.stop()


@pytest.mark.asyncio
async def test_manager_starts_open_websearch_with_engine_and_proxy_env():
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        with patch("agent_controller.mcp.manager.settings.mcp_playwright_enabled", False):
            with patch("agent_controller.mcp.manager.settings.mcp_uia_enabled", False):
                with patch("agent_controller.mcp.manager.settings.mcp_context7_enabled", False):
                    with patch("agent_controller.mcp.manager.settings.mcp_duckduckgo_enabled", False):
                        with patch("agent_controller.mcp.manager.settings.mcp_open_websearch_enabled", True):
                            with patch("agent_controller.mcp.manager.settings.open_websearch_default_engine", "baidu"):
                                with patch("agent_controller.mcp.manager.settings.open_websearch_allowed_engines", "bing,baidu"):
                                    with patch("agent_controller.mcp.manager.settings.open_websearch_use_proxy", True):
                                        with patch("agent_controller.mcp.manager.settings.open_websearch_proxy_url", "http://127.0.0.1:7890"):
                                            await manager.start()
    assert "open_websearch" in manager._servers
    cmd, env = mock_client.connect.await_args.args
    assert f"open-websearch@{OPEN_WEBSEARCH_VERSION}" in cmd
    assert "--prefer-offline" in cmd
    assert env["MODE"] == "stdio"
    assert env["DEFAULT_SEARCH_ENGINE"] == "baidu"
    assert env["ALLOWED_SEARCH_ENGINES"] == "bing,baidu"
    assert env["USE_PROXY"] == "true"
    assert env["PROXY_URL"] == "http://127.0.0.1:7890"
    await manager.stop()
    mock_client.close.assert_called_once()
