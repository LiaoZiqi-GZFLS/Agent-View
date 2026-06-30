"""Tests for the Open-WebSearch setup/guidance skill."""
from unittest.mock import patch

from agent_controller.skills.builtin.open_websearch_setup_skill import (
    OpenWebSearchSetupSkill,
)


def test_setup_skill_returns_guidance():
    skill = OpenWebSearchSetupSkill()
    result = skill.run({})
    assert result.success is True
    assert "MCP_OPEN_WEBSEARCH_ENABLED" in result.output
    assert (
        "npx skills add https://github.com/Aas-ee/open-webSearch"
        in result.output
    )
    # Mentions at least one engine name.
    assert "bing" in result.output.lower()


def test_setup_skill_reports_runtime_found():
    skill = OpenWebSearchSetupSkill()
    with patch(
        "agent_controller.skills.builtin.open_websearch_setup_skill.shutil.which",
        return_value="C:/path/to/npx",
    ):
        result = skill.run({})
    # Discriminating: "not found".lower() also contains "found", so assert the
    # positive marker the skill emits ("Detected: npx=found, node=found").
    assert "npx=found" in result.output


def test_setup_skill_reports_runtime_not_found():
    skill = OpenWebSearchSetupSkill()
    with patch(
        "agent_controller.skills.builtin.open_websearch_setup_skill.shutil.which",
        return_value=None,
    ):
        result = skill.run({})
    assert result.success is True
    assert "not found" in result.output.lower()


def test_setup_skill_probe_failure_degrades():
    skill = OpenWebSearchSetupSkill()
    with patch(
        "agent_controller.skills.builtin.open_websearch_setup_skill.shutil.which",
        side_effect=OSError("boom"),
    ):
        result = skill.run({})
    assert result.success is True
    assert "unknown" in result.output.lower()
