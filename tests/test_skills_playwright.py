"""Tests for Playwright skill routing to MCP server."""
from unittest.mock import Mock, patch

import pytest

from agent_controller.skills.builtin.playwright_skill import PlaywrightSkill


def test_playwright_skill_routes_call():
    skill = PlaywrightSkill()
    mock_client = Mock()
    mock_client.call_tool_sync = Mock(
        return_value={"isError": False, "content": [{"type": "text", "text": "ok"}]}
    )
    manager = Mock()
    manager.get_client.return_value = mock_client
    with patch(
        "agent_controller.skills.builtin.playwright_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run(
            {"tool": "browser_navigate", "tool_args": {"url": "https://example.com"}}
        )
    assert result.success is True
    assert "ok" in result.output
    mock_client.call_tool_sync.assert_called_once_with(
        "browser_navigate", {"url": "https://example.com"}
    )


def test_playwright_skill_missing_client():
    skill = PlaywrightSkill()
    manager = Mock()
    manager.get_client.return_value = None
    with patch(
        "agent_controller.skills.builtin.playwright_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run({"tool": "browser_navigate", "tool_args": {}})
    assert result.success is False
    assert "not available" in result.output.lower()
