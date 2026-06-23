"""Tests for context skill and tool."""
from agent_controller.agent.tools import ContextTool
from agent_controller.memory.models import TrajectoryStep
from agent_controller.memory.recorder import (
    TrajectoryRecorder,
    clear_current_recorder,
    set_current_recorder,
)
from agent_controller.skills.builtin.context_skill import ContextSkill
from agent_controller.skills.registry import SkillRegistry


def test_context_skill_reports_no_session():
    clear_current_recorder()
    skill = ContextSkill()
    result = skill.run({})
    assert result.success is True
    assert "no active session" in result.output.lower()
    assert "Loaded skills" in result.output


def test_context_skill_reports_step_count():
    recorder = TrajectoryRecorder(task="calculate sum")
    recorder.steps = [TrajectoryStep(tool="click", target="btn_1") for _ in range(5)]
    set_current_recorder(recorder)
    try:
        skill = ContextSkill()
        result = skill.run({})
        assert result.success is True
        assert "Recorded actions: 5" in result.output
        assert "calculate sum" in result.output
    finally:
        clear_current_recorder()


def test_context_skill_lists_skills():
    skill = ContextSkill()
    result = skill.run({})
    assert result.success is True
    assert "Loaded skills" in result.output
    assert "- context" in result.output
    assert "- init" in result.output
    assert "- compact" in result.output


def test_context_skill_reports_configuration():
    skill = ContextSkill()
    result = skill.run({})
    assert result.success is True
    assert "memory_enabled:" in result.output
    assert "recovery_enabled:" in result.output


def test_context_tool_is_registered_as_skill():
    reg = SkillRegistry()
    skill_names = {s["name"] for s in reg.list()}
    assert "context" in skill_names


def test_context_tool_forward():
    recorder = TrajectoryRecorder(task="test")
    recorder.steps = [TrajectoryStep(tool="click", target="btn_1")]
    set_current_recorder(recorder)
    try:
        tool = ContextTool()
        output = tool.forward()
        assert "Agent Controller Context" in output
        assert "Recorded actions: 1" in output
    finally:
        clear_current_recorder()
