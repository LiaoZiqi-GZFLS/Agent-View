"""Step-by-step TDD workflow skill."""
from typing import Any, Dict

from agent_controller.code.tests import CodeTests
from agent_controller.skills.base import Skill, SkillResult


class TestDrivenDevelopmentSkill(Skill):
    name = "test_driven_development"
    description = "Run a TDD loop: write failing test, implement, run tests, commit"
    parameters = {
        "type": "object",
        "properties": {
            "plan_path": {"type": "string"},
            "test_path": {"type": "string"},
        },
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        # Placeholder: parse plan and run tests against target
        ct = CodeTests()
        res = ct.run_tests(args.get("test_path", ""))
        return SkillResult(success=res["success"], output=f"TDD check: {res['summary']}")
