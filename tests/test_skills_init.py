"""Tests for init skill and tool."""
from unittest.mock import patch

from agent_controller.agent.tools import InitTool
from agent_controller.skills.builtin.init_skill import InitSkill
from agent_controller.skills.registry import SkillRegistry


def test_init_skill_generates_controller_md(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    skill = InitSkill()
    result = skill.run({"output_path": "CONTROLLER.md", "overwrite": False})
    assert result.success is True
    assert "CONTROLLER.md" in result.output
    assert (tmp_path / "CONTROLLER.md").exists()


def test_init_skill_default_output_is_controller_md(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    skill = InitSkill()
    result = skill.run({})
    assert result.success is True
    assert (tmp_path / "CONTROLLER.md").exists()


def test_init_skill_skips_when_no_changes(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    (tmp_path / "CONTROLLER.md").write_text("# existing", encoding="utf-8")
    skill = InitSkill()
    result = skill.run({"output_path": "CONTROLLER.md", "overwrite": False})
    assert result.success is True
    assert "No recent changes detected" in result.output
    assert (tmp_path / "CONTROLLER.md").read_text(encoding="utf-8") == "# existing"


def test_init_skill_overwrites_when_requested(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    (tmp_path / "CONTROLLER.md").write_text("existing", encoding="utf-8")
    skill = InitSkill()
    result = skill.run({"output_path": "CONTROLLER.md", "overwrite": True})
    assert result.success is True
    content = (tmp_path / "CONTROLLER.md").read_text(encoding="utf-8")
    assert "existing" not in content
    assert "CONTROLLER.md" in content


def test_init_skill_reads_readme_description(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    (tmp_path / "README.md").write_text("# My Project\n\nThis is a test project.", encoding="utf-8")
    skill = InitSkill()
    result = skill.run({"output_path": "CONTROLLER.md", "overwrite": True})
    assert result.success is True
    content = (tmp_path / "CONTROLLER.md").read_text(encoding="utf-8")
    assert "This is a test project." in content


def _make_newer_source_file(tmp_path):
    src = tmp_path / "src" / "demo"
    src.mkdir(parents=True)
    (src / "__init__.py").write_text('"""Demo package."""', encoding="utf-8")


def test_init_skill_improves_when_changes_detected(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    monkeypatch.setattr("agent_controller.skills.builtin.init_skill.settings.llm_api_key", "test-key")

    (tmp_path / "CONTROLLER.md").write_text("# old", encoding="utf-8")
    _make_newer_source_file(tmp_path)

    improved = "# CONTROLLER.md\n\nImproved by LLM."
    with patch("smolagents.LiteLLMModel") as mock_model:
        instance = mock_model.return_value
        instance.return_value = improved
        skill = InitSkill()
        result = skill.run({"output_path": "CONTROLLER.md", "overwrite": False})

    assert result.success is True
    assert "Incrementally improved" in result.output
    assert (tmp_path / "CONTROLLER.md").read_text(encoding="utf-8") == improved


def test_init_skill_no_update_when_llm_declines(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    monkeypatch.setattr("agent_controller.skills.builtin.init_skill.settings.llm_api_key", "test-key")

    (tmp_path / "CONTROLLER.md").write_text("# old", encoding="utf-8")
    _make_newer_source_file(tmp_path)

    with patch("smolagents.LiteLLMModel") as mock_model:
        instance = mock_model.return_value
        instance.return_value = "NO_UPDATE_NEEDED\nAlready accurate."
        skill = InitSkill()
        result = skill.run({"output_path": "CONTROLLER.md", "overwrite": False})

    assert result.success is True
    assert "does not need updating" in result.output
    assert (tmp_path / "CONTROLLER.md").read_text(encoding="utf-8") == "# old"


def test_init_skill_fails_when_llm_unavailable_and_changes_detected(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    monkeypatch.setattr("agent_controller.skills.builtin.init_skill.settings.llm_api_key", "")

    (tmp_path / "CONTROLLER.md").write_text("# old", encoding="utf-8")
    _make_newer_source_file(tmp_path)

    skill = InitSkill()
    result = skill.run({"output_path": "CONTROLLER.md", "overwrite": False})
    assert result.success is False
    assert "LLM_API_KEY is not configured" in result.output


def test_init_tool_is_registered():
    reg = SkillRegistry()
    skill_names = {s["name"] for s in reg.list()}
    assert "init" in skill_names


def test_init_tool_forward(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    tool = InitTool()
    output = tool.forward(output_path="CONTROLLER.md", overwrite=True)
    assert "Generated" in output
    assert (tmp_path / "CONTROLLER.md").exists()
