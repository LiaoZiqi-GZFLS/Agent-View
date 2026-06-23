"""Tests for compact skill and tool."""
from agent_controller.agent.tools import CompactTool
from agent_controller.memory.models import TrajectoryStep
from agent_controller.memory.recorder import (
    TrajectoryRecorder,
    clear_current_recorder,
    set_current_recorder,
)
from agent_controller.skills.builtin.compact_skill import CompactSkill
from agent_controller.skills.registry import SkillRegistry


def test_compact_skill_summarizes_steps():
    recorder = TrajectoryRecorder(task="test")
    recorder.steps = [
        TrajectoryStep(tool="click", target="btn_1", outcome="changed"),
        TrajectoryStep(tool="type", target="input_1", text="hello", outcome="changed"),
        TrajectoryStep(tool="press", key="enter", outcome="changed"),
    ]
    set_current_recorder(recorder)
    try:
        skill = CompactSkill()
        result = skill.run({"keep_recent": 0})
        assert result.success is True
        assert "Compacted summary" in result.output
        assert len(recorder.steps) == 1
        assert recorder.steps[0].tool == "compact"
    finally:
        clear_current_recorder()


def test_compact_skill_keeps_recent_steps():
    recorder = TrajectoryRecorder(task="test")
    recorder.steps = [
        TrajectoryStep(tool="click", target="btn_1"),
        TrajectoryStep(tool="type", target="input_1", text="hello"),
        TrajectoryStep(tool="press", key="enter"),
    ]
    set_current_recorder(recorder)
    try:
        skill = CompactSkill()
        result = skill.run({"keep_recent": 2})
        assert result.success is True
        assert len(recorder.steps) == 3  # 1 compact + 2 kept
        assert recorder.steps[0].tool == "compact"
        assert recorder.steps[-1].tool == "press"
    finally:
        clear_current_recorder()


def test_compact_skill_no_op_when_few_steps():
    recorder = TrajectoryRecorder(task="test")
    recorder.steps = [TrajectoryStep(tool="click", target="btn_1")]
    set_current_recorder(recorder)
    try:
        skill = CompactSkill()
        result = skill.run({"keep_recent": 5})
        assert result.success is True
        assert "nothing to compact" in result.output.lower()
        assert len(recorder.steps) == 1
    finally:
        clear_current_recorder()


def test_compact_skill_requires_active_session():
    clear_current_recorder()
    skill = CompactSkill()
    result = skill.run({})
    assert result.success is False
    assert "no active session" in result.output.lower()


def test_compact_tool_is_registered_as_skill():
    reg = SkillRegistry()
    skill_names = {s["name"] for s in reg.list()}
    assert "compact" in skill_names


def test_compact_tool_forward():
    recorder = TrajectoryRecorder(task="test")
    recorder.steps = [
        TrajectoryStep(tool="click", target="btn_1"),
        TrajectoryStep(tool="type", target="input_1", text="hello"),
    ]
    set_current_recorder(recorder)
    try:
        tool = CompactTool()
        output = tool.forward(keep_recent=0)
        assert "Compacted summary" in output
        assert len(recorder.steps) == 1
    finally:
        clear_current_recorder()
