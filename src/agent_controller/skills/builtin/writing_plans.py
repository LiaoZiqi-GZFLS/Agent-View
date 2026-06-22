"""Generate an implementation plan from a spec document."""
from pathlib import Path
from typing import Any, Dict

from agent_controller.config import settings
from agent_controller.code.files import CodeFiles
from agent_controller.skills.base import Skill, SkillResult


class WritingPlansSkill(Skill):
    name = "writing_plans"
    description = "Read a spec and write an implementation plan to docs/superpowers/plans/"
    parameters = {
        "type": "object",
        "properties": {
            "spec_path": {"type": "string", "description": "Path to the spec markdown file"},
            "goal": {"type": "string", "description": "One-sentence goal"},
        },
        "required": ["spec_path"],
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        spec_path = Path(args.get("spec_path", "")).resolve()
        if not spec_path.exists():
            return SkillResult(success=False, output=f"Spec not found: {spec_path}")
        spec_text = spec_path.read_text(encoding="utf-8")
        goal = args.get("goal", "Implement feature")
        plan = f"# {goal} Implementation Plan\n\nBased on {spec_path.name}.\n\n## Tasks\n\n- [ ] Task 1\n- [ ] Task 2\n- [ ] Task 3\n"
        out_dir = Path(settings.code_working_dir).resolve() / "docs" / "superpowers" / "plans"
        out_dir.mkdir(parents=True, exist_ok=True)
        date = "2026-06-23"
        out_file = out_dir / f"{date}-{goal.replace(' ', '-').lower()}.md"
        files = CodeFiles()
        files.write_file(str(out_file.relative_to(Path(settings.code_working_dir).resolve())), plan)
        return SkillResult(success=True, output=f"Plan written to {out_file}", artifacts={"plan_path": str(out_file)})
