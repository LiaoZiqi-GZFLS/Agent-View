"""Report current context usage and loaded resources.

Provides a lightweight equivalent of Claude Code's /context: it reports the
current session's trajectory size, available skills, and active configuration.
"""
import json
from typing import Any, Dict, List

from agent_controller.config import settings
from agent_controller.memory.recorder import get_current_recorder
from agent_controller.recovery.stack import get_current_stack
from agent_controller.skills.base import Skill, SkillResult
from agent_controller.skills.registry import SkillRegistry


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 characters per token for CJK/Latin mixed text."""
    return max(1, len(text) // 4)


class ContextSkill(Skill):
    name = "context"
    description = (
        "Show the current agent context usage: recorded action count, "
        "approximate token budget, loaded skills, and active configuration. "
        "Invoke when the conversation feels long or before a large operation."
    )
    parameters = {
        "type": "object",
        "properties": {},
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        recorder = get_current_recorder()

        # Trajectory info
        if recorder is not None:
            step_count = len(recorder.steps)
            traj_json = json.dumps(
                [s.to_dict() for s in recorder.steps], ensure_ascii=False, separators=(",", ":")
            )
            traj_tokens = _estimate_tokens(traj_json)
            task_preview = recorder.task[:80]
        else:
            step_count = 0
            traj_tokens = 0
            task_preview = "(no active session)"

        # Recovery info
        stack = get_current_stack()
        checkpoint_count = len(stack.entries) if stack else 0

        # Skills
        try:
            registry = SkillRegistry()
            skills: List[str] = sorted(s["name"] for s in registry.list())
        except Exception:  # noqa: BLE001 - best-effort
            skills = []

        lines = [
            "# Agent Controller Context",
            "",
            f"Task: {task_preview}",
            f"Recorded actions: {step_count}",
            f"Estimated trajectory tokens: {traj_tokens}",
            f"Checkpoints: {checkpoint_count}",
            "",
            "## Active configuration",
            f"- memory_enabled: {settings.memory_enabled}",
            f"- recovery_enabled: {settings.recovery_enabled}",
            f"- skill_enabled: {settings.skill_enabled}",
            f"- verify_actions: {settings.verify_actions}",
            f"- mcp_playwright_enabled: {settings.mcp_playwright_enabled}",
            f"- mcp_uia_enabled: {settings.mcp_uia_enabled}",
            f"- mcp_context7_enabled: {settings.mcp_context7_enabled}",
            f"- mcp_host_enabled: {settings.mcp_host_enabled}",
            "",
            "## Loaded skills",
        ]
        if skills:
            for name in skills:
                lines.append(f"- {name}")
        else:
            lines.append("(skill list unavailable)")

        lines.append("")
        if step_count > 20:
            lines.append("Tip: trajectory is getting long; consider calling compact() to summarize earlier steps.")
        else:
            lines.append("Tip: context usage is light.")

        return SkillResult(success=True, output="\n".join(lines))
