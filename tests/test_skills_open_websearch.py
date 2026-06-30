"""Tests for Open-WebSearch skill routing to the MCP server."""
from unittest.mock import Mock, patch

from agent_controller.skills.builtin.open_websearch_skill import OpenWebSearchSkill


def test_open_websearch_skill_routes_search():
    skill = OpenWebSearchSkill()
    mock_client = Mock()
    mock_client.call_tool_sync = Mock(
        return_value={
            "isError": False,
            "content": [
                {"type": "text", "text": "1. Result Title\n   https://x\n   snippet"}
            ],
        }
    )
    manager = Mock()
    manager.get_client.return_value = mock_client
    with patch(
        "agent_controller.skills.builtin.open_websearch_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run(
            {
                "tool": "search",
                "tool_args": {"query": "python asyncio", "limit": 5},
            }
        )
    assert result.success is True
    assert "Result Title" in result.output
    mock_client.call_tool_sync.assert_called_once_with(
        "search",
        {"query": "python asyncio", "limit": 5},
    )


def test_open_websearch_skill_missing_client_points_to_setup():
    skill = OpenWebSearchSkill()
    manager = Mock()
    manager.get_client.return_value = None
    with patch(
        "agent_controller.skills.builtin.open_websearch_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run({"tool": "search", "tool_args": {"query": "x"}})
    assert result.success is False
    assert "not available" in result.output.lower()
    assert "open_websearch_setup" in result.output


def test_open_websearch_skill_tool_error():
    skill = OpenWebSearchSkill()
    mock_client = Mock()
    mock_client.call_tool_sync = Mock(side_effect=RuntimeError("connection failed"))
    manager = Mock()
    manager.get_client.return_value = mock_client
    with patch(
        "agent_controller.skills.builtin.open_websearch_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run({"tool": "search", "tool_args": {"query": "x"}})
    assert result.success is False
    assert "failed" in result.output.lower()
