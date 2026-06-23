"""Tests for init skill and tool."""
import tempfile
from pathlib import Path

from agent_controller.agent.tools import InitTool
from agent_controller.skills.builtin.init_skill import InitSkill
from agent_controller.skills.registry import SkillRegistry


def test_init_skill_generates_claude_md(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    skill = InitSkill()
    result = skill.run({"output_path": "CLAUDE.md", "overwrite": False})
    assert result.success is True
    assert "CLAUDE.md" in result.output
    assert (tmp_path / "CLAUDE.md").exists()


def test_init_skill_refuses_overwrite_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    (tmp_path / "CLAUDE.md").write_text("existing", encoding="utf-8")
    skill = InitSkill()
    result = skill.run({"output_path": "CLAUDE.md", "overwrite": False})
    assert result.success is False
    assert "already exists" in result.output.lower()


def test_init_skill_overwrites_when_requested(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    (tmp_path / "CLAUDE.md").write_text("existing", encoding="utf-8")
    skill = InitSkill()
    result = skill.run({"output_path": "CLAUDE.md", "overwrite": True})
    assert result.success is True
    content = (tmp_path / "CLAUDE.md").read_text(encoding="utf-8")
    assert "existing" not in content
    assert "CLAUDE.md" in content


def test_init_skill_reads_readme_description(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    (tmp_path / "README.md").write_text("# My Project\n\nThis is a test project.", encoding="utf-8")
    skill = InitSkill()
    result = skill.run({"output_path": "CLAUDE.md", "overwrite": True})
    assert result.success is True
    content = (tmp_path / "CLAUDE.md").read_text(encoding="utf-8")
    assert "This is a test project." in content


def test_init_tool_is_registered():
    agent_tools = ["init"]  # Tool class itself
    reg = SkillRegistry()
    skill_names = {s["name"] for s in reg.list()}
    assert "init" in skill_names


def test_init_tool_forward(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    tool = InitTool()
    output = tool.forward(output_path="CLAUDE.md", overwrite=True)
    assert "Generated" in output
    assert (tmp_path / "CLAUDE.md").exists()
