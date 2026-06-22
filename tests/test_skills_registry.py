"""Tests for skill base class and registry."""
import pytest

from agent_controller.skills.base import Skill, SkillResult
from agent_controller.skills.registry import SkillRegistry


class HelloSkill(Skill):
    name = "hello"
    description = "say hello"
    parameters = {"type": "object", "properties": {"who": {"type": "string"}}}

    def run(self, args):
        return SkillResult(success=True, output=f"hello {args.get('who', 'world')}")


def test_register_and_invoke():
    reg = SkillRegistry()
    reg.register(HelloSkill())
    res = reg.invoke("hello", {"who": "alice"})
    assert res.success is True
    assert res.output == "hello alice"


def test_builtin_skills_are_loaded():
    reg = SkillRegistry()
    names = {s["name"] for s in reg.list()}
    assert "writing_plans" in names
    assert "test_driven_development" in names


def test_invoke_missing_skill_returns_failure():
    reg = SkillRegistry()
    res = reg.invoke("missing", {})
    assert res.success is False
    assert "not found" in res.output.lower()


def test_list_returns_metadata():
    reg = SkillRegistry()
    items = reg.list()
    assert all("name" in i and "description" in i and "parameters" in i for i in items)
