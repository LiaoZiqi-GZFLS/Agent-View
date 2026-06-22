"""Tests for built-in skills."""
import tempfile
from pathlib import Path

from agent_controller.skills.registry import SkillRegistry


def test_writing_plans_creates_plan_file(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    monkeypatch.setattr("agent_controller.skills.builtin.writing_plans.settings.code_working_dir", str(tmp_path))
    spec = tmp_path / "spec.md"
    spec.write_text("Goal: add hello feature", encoding="utf-8")
    reg = SkillRegistry()
    res = reg.invoke("writing_plans", {"spec_path": str(spec), "goal": "add hello"})
    assert res.success is True
    assert "plan" in res.output.lower()
    # Check that a .md file was created under docs/superpowers/plans/
    plan_files = list(tmp_path.rglob("*.md"))
    assert len(plan_files) > 0
    assert any("plans" in str(p).lower() for p in plan_files)
