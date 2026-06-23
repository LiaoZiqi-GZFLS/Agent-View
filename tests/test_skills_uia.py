"""Tests for UIA skill routing to MCP server."""
from unittest.mock import Mock, patch

import pytest

from agent_controller.skills.builtin.uia_skill import UiaSkill


def test_uia_skill_routes_call():
    skill = UiaSkill()
    mock_client = Mock()
    mock_client.call_tool_sync = Mock(
        return_value={"isError": False, "content": [{"type": "text", "text": "window found"}]}
    )
    manager = Mock()
    manager.get_client.return_value = mock_client
    with patch(
        "agent_controller.skills.builtin.uia_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run({"tool": "uia_dump_tree", "tool_args": {}})
    assert result.success is True
    assert "window found" in result.output
    mock_client.call_tool_sync.assert_called_once_with("uia_dump_tree", {})


def test_uia_skill_missing_client():
    skill = UiaSkill()
    manager = Mock()
    manager.get_client.return_value = None
    with patch(
        "agent_controller.skills.builtin.uia_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run({"tool": "uia_dump_tree", "tool_args": {}})
    assert result.success is False
    assert "not available" in result.output.lower()
