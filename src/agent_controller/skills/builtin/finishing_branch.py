"""Branch completion workflow skill."""
from typing import Any, Dict

from agent_controller.code.tests import CodeTests
from agent_controller.skills.base import Skill, SkillResult


class FinishingBranchSkill(Skill):
    name = "finishing_branch"
    description = "Verify tests and merge/finish the current development branch"
    parameters = {
        "type": "object",
        "properties": {"base_branch": {"type": "string", "default": "main"}},
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        ct = CodeTests()
        res = ct.run_tests()
        if not res["success"]:
            return SkillResult(success=False, output=f"Tests failing: {res['summary']}")
        return SkillResult(success=True, output=f"Tests green ({res['summary']}). Ready to merge.")
