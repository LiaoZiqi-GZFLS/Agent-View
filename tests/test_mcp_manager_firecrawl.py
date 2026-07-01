"""Firecrawl launch wiring: env injection + start gating in McpManager."""
import asyncio
from unittest.mock import AsyncMock, Mock, patch

from agent_controller.mcp.manager import McpManager, FIRECRAWL_MCP_VERSION


def _disable_other_servers(st):
    st.mcp_playwright_enabled = False
    st.mcp_uia_enabled = False
    st.mcp_context7_enabled = False
    st.mcp_duckduckgo_enabled = False
    st.mcp_open_websearch_enabled = False


def test_firecrawl_started_with_key_and_env():
    with patch("agent_controller.mcp.manager.settings") as st, \
         patch("agent_controller.mcp.manager.McpClient") as MockClient:
        _disable_other_servers(st)
        st.mcp_firecrawl_enabled = True
        st.firecrawl_api_key = "fc-secret"
        st.firecrawl_api_url = ""
        client = Mock()
        client.connect = AsyncMock(return_value=None)
        MockClient.return_value = client

        asyncio.run(McpManager().start())

        client.connect.assert_awaited_once()
        cmd, env = client.connect.await_args.args
        assert cmd[-2:] == ["-y", f"firecrawl-mcp@{FIRECRAWL_MCP_VERSION}"]
        assert "--prefer-offline" in cmd
        assert env["FIRECRAWL_API_KEY"] == "fc-secret"
        assert "FIRECRAWL_API_URL" not in env


def test_firecrawl_started_with_self_hosted_url():
    with patch("agent_controller.mcp.manager.settings") as st, \
         patch("agent_controller.mcp.manager.McpClient") as MockClient:
        _disable_other_servers(st)
        st.mcp_firecrawl_enabled = True
        st.firecrawl_api_key = ""
        st.firecrawl_api_url = "http://localhost:3002"
        client = Mock()
        client.connect = AsyncMock(return_value=None)
        MockClient.return_value = client

        asyncio.run(McpManager().start())

        client.connect.assert_awaited_once()
        _cmd, env = client.connect.await_args.args
        assert env["FIRECRAWL_API_URL"] == "http://localhost:3002"


def test_firecrawl_not_started_when_no_credentials():
    with patch("agent_controller.mcp.manager.settings") as st, \
         patch("agent_controller.mcp.manager.McpClient") as MockClient:
        _disable_other_servers(st)
        st.mcp_firecrawl_enabled = True
        st.firecrawl_api_key = ""
        st.firecrawl_api_url = ""

        asyncio.run(McpManager().start())

        MockClient.assert_not_called()
