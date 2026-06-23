"""Tests for Context7 skill routing to MCP server."""
from unittest.mock import Mock, patch

import pytest

from agent_controller.skills.builtin.context7_skill import Context7Skill


def test_context7_skill_routes_resolve_library():
    skill = Context7Skill()
    mock_client = Mock()
    mock_client.call_tool_sync = Mock(
        return_value={
            "isError": False,
            "content": [{"type": "text", "text": "- Requests (/psf/requests)"}],
        }
    )
    manager = Mock()
    manager.get_client.return_value = mock_client
    with patch(
        "agent_controller.skills.builtin.context7_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run(
            {
                "tool": "context7_resolve_library",
                "tool_args": {"library_name": "requests", "query": "python http"},
            }
        )
    assert result.success is True
    assert "Requests" in result.output
    mock_client.call_tool_sync.assert_called_once_with(
        "context7_resolve_library",
        {"library_name": "requests", "query": "python http"},
    )


def test_context7_skill_routes_query_docs():
    skill = Context7Skill()
    mock_client = Mock()
    mock_client.call_tool_sync = Mock(
        return_value={
            "isError": False,
            "content": [{"type": "text", "text": "### Setup\nInstall with pip."}],
        }
    )
    manager = Mock()
    manager.get_client.return_value = mock_client
    with patch(
        "agent_controller.skills.builtin.context7_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run(
            {
                "tool": "context7_query_docs",
                "tool_args": {
                    "library_id": "/psf/requests",
                    "query": "how to install",
                    "tokens": 500,
                },
            }
        )
    assert result.success is True
    assert "Setup" in result.output


def test_context7_skill_missing_client():
    skill = Context7Skill()
    manager = Mock()
    manager.get_client.return_value = None
    with patch(
        "agent_controller.skills.builtin.context7_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run(
            {"tool": "context7_resolve_library", "tool_args": {}}
        )
    assert result.success is False
    assert "not available" in result.output.lower()


def test_context7_skill_tool_error():
    skill = Context7Skill()
    mock_client = Mock()
    mock_client.call_tool_sync = Mock(side_effect=RuntimeError("connection failed"))
    manager = Mock()
    manager.get_client.return_value = mock_client
    with patch(
        "agent_controller.skills.builtin.context7_skill.get_mcp_manager",
        return_value=manager,
    ):
        result = skill.run(
            {
                "tool": "context7_query_docs",
                "tool_args": {"library_id": "/x/y", "query": "z"},
            }
        )
    assert result.success is False
    assert "failed" in result.output.lower()
