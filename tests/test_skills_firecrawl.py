"""Tests for Firecrawl skill routing to the MCP server."""
from unittest.mock import Mock, patch

from agent_controller.skills.builtin.firecrawl_skill import FirecrawlSkill


def test_firecrawl_skill_routes_scrape():
    skill = FirecrawlSkill()
    mock_client = Mock()
    mock_client.call_tool_sync = Mock(
        return_value={
            "isError": False,
            "content": [{"type": "text", "text": "# Example Domain"}],
        }
    )
    manager = Mock()
    manager.get_client.return_value = mock_client
    with patch(
        "agent_controller.skills.builtin.firecrawl_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run(
            {
                "tool": "firecrawl_scrape",
                "tool_args": {"url": "https://example.com", "formats": ["markdown"]},
            }
        )
    assert result.success is True
    assert "Example Domain" in result.output
    mock_client.call_tool_sync.assert_called_once_with(
        "firecrawl_scrape",
        {"url": "https://example.com", "formats": ["markdown"]},
    )


def test_firecrawl_skill_routes_crawl():
    skill = FirecrawlSkill()
    mock_client = Mock()
    mock_client.call_tool_sync = Mock(
        return_value={
            "isError": False,
            "content": [{"type": "text", "text": "job id: crawl-123"}],
        }
    )
    manager = Mock()
    manager.get_client.return_value = mock_client
    with patch(
        "agent_controller.skills.builtin.firecrawl_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run(
            {
                "tool": "firecrawl_crawl",
                "tool_args": {"url": "https://example.com", "limit": 10},
            }
        )
    assert result.success is True
    assert "crawl-123" in result.output


def test_firecrawl_skill_missing_client():
    skill = FirecrawlSkill()
    manager = Mock()
    manager.get_client.return_value = None
    with patch(
        "agent_controller.skills.builtin.firecrawl_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run({"tool": "firecrawl_scrape", "tool_args": {}})
    assert result.success is False
    assert "not available" in result.output.lower()


def test_firecrawl_skill_tool_error():
    skill = FirecrawlSkill()
    mock_client = Mock()
    mock_client.call_tool_sync = Mock(side_effect=RuntimeError("connection failed"))
    manager = Mock()
    manager.get_client.return_value = mock_client
    with patch(
        "agent_controller.skills.builtin.firecrawl_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run(
            {"tool": "firecrawl_map", "tool_args": {"url": "https://example.com"}}
        )
    assert result.success is False
    assert "failed" in result.output.lower()
