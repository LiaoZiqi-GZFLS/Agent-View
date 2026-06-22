"""Generate a code review request."""
from typing import Any, Dict

from agent_controller.code.files import CodeFiles
from agent_controller.skills.base import Skill, SkillResult


class RequestingCodeReviewSkill(Skill):
    name = "requesting_code_review"
    description = "Generate a code review checklist for given files"
    parameters = {
        "type": "object",
        "properties": {"files": {"type": "array", "items": {"type": "string"}}},
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        files = args.get("files", [])
        cf = CodeFiles()
        summaries = []
        for f in files:
            content = cf.read_file(f)
            line_count = len(content.splitlines())
            summaries.append(f"- `{f}` ({line_count} lines)")
        body = "## Code Review Request\n\nFiles:\n" + "\n".join(summaries) + "\n\n### Checklist\n- [ ] Logic correctness\n- [ ] Tests coverage\n- [ ] Error handling\n- [ ] Documentation\n"
        return SkillResult(success=True, output=body)
