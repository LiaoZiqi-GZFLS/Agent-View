"""Tests for DuckDuckGo skill routing to the MCP server."""
from unittest.mock import Mock, patch

from agent_controller.skills.builtin.duckduckgo_skill import DuckDuckGoSkill


def test_duckduckgo_skill_routes_search():
    skill = DuckDuckGoSkill()
    mock_client = Mock()
    mock_client.call_tool_sync = Mock(
        return_value={
            "isError": False,
            "content": [
                {"type": "text", "text": "1. Asyncio Guide\n   https://x\n   intro"}
            ],
        }
    )
    manager = Mock()
    manager.get_client.return_value = mock_client
    with patch(
        "agent_controller.skills.builtin.duckduckgo_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run(
            {
                "tool": "duckduckgo_search",
                "tool_args": {"query": "python asyncio", "max_results": 5},
            }
        )
    assert result.success is True
    assert "Asyncio Guide" in result.output
    mock_client.call_tool_sync.assert_called_once_with(
        "duckduckgo_search",
        {"query": "python asyncio", "max_results": 5},
    )


def test_duckduckgo_skill_routes_fetch():
    skill = DuckDuckGoSkill()
    mock_client = Mock()
    mock_client.call_tool_sync = Mock(
        return_value={
            "isError": False,
            "content": [{"type": "text", "text": "Example Domain body text"}],
        }
    )
    manager = Mock()
    manager.get_client.return_value = mock_client
    with patch(
        "agent_controller.skills.builtin.duckduckgo_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run(
            {
                "tool": "duckduckgo_fetch_content",
                "tool_args": {"url": "https://example.com"},
            }
        )
    assert result.success is True
    assert "Example Domain" in result.output


def test_duckduckgo_skill_missing_client():
    skill = DuckDuckGoSkill()
    manager = Mock()
    manager.get_client.return_value = None
    with patch(
        "agent_controller.skills.builtin.duckduckgo_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run({"tool": "duckduckgo_search", "tool_args": {"query": "x"}})
    assert result.success is False
    assert "not available" in result.output.lower()


def test_duckduckgo_skill_tool_error():
    skill = DuckDuckGoSkill()
    mock_client = Mock()
    mock_client.call_tool_sync = Mock(side_effect=RuntimeError("connection failed"))
    manager = Mock()
    manager.get_client.return_value = mock_client
    with patch(
        "agent_controller.skills.builtin.duckduckgo_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run(
            {"tool": "duckduckgo_search", "tool_args": {"query": "x"}}
        )
    assert result.success is False
    assert "failed" in result.output.lower()
