"""Compact the current session trajectory to reduce context usage.

Summarizes the steps collected so far into a single compact step and, when
invoked inside an active recorded run, replaces the full step list with the
summary plus any recently-kept steps.
"""
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List

from agent_controller.memory.models import TrajectoryStep
from agent_controller.memory.recorder import get_current_recorder
from agent_controller.skills.base import Skill, SkillResult


def _summarize_steps(steps: List[TrajectoryStep]) -> str:
    """Create a concise human-readable summary of a list of steps."""
    if not steps:
        return "No actions recorded yet."

    total = len(steps)
    tool_counts = Counter(s.tool for s in steps)
    lines = [f"Compacted summary of {total} previous actions ({datetime.now().isoformat(timespec='seconds')}):"]
    lines.append("- Tools used: " + ", ".join(f"{t}={c}" for t, c in tool_counts.most_common()))

    # Mention a few representative targets
    targets: List[str] = []
    for s in steps:
        target = s.target or s.app_name or s.name or s.path
        if target and target not in targets:
            targets.append(target)
        if len(targets) >= 5:
            break
    if targets:
        lines.append("- Key targets: " + ", ".join(targets))

    # Mention final action if informative
    last = steps[-1]
    lines.append(f"- Last action: {last.tool}")
    return "\n".join(lines)


class CompactSkill(Skill):
    name = "compact"
    description = (
        "Summarize the current session's action history to reduce token usage. "
        "Use when the conversation is getting long or when you want to condense "
        "earlier steps before continuing. Keeps the most recent N steps untouched "
        "if keep_recent is set."
    )
    parameters = {
        "type": "object",
        "properties": {
            "keep_recent": {
                "type": "integer",
                "description": "Number of most recent steps to preserve uncompressed",
                "default": 0,
            },
        },
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        keep_recent = max(0, int(args.get("keep_recent", 0)))
        recorder = get_current_recorder()

        if recorder is None:
            return SkillResult(
                success=False,
                output="No active session to compact. Start a task first, or invoke compact inside a recorded run.",
            )

        steps = recorder.steps
        if len(steps) <= keep_recent:
            return SkillResult(
                success=True,
                output=f"Only {len(steps)} action(s) recorded; nothing to compact (keep_recent={keep_recent}).",
            )

        split_at = len(steps) - keep_recent
        old_steps = steps[:split_at]
        kept_steps = steps[split_at:]
        summary_text = _summarize_steps(old_steps)

        compact_step = TrajectoryStep(
            tool="compact",
            text=summary_text,
            outcome="unverified",
        )
        recorder.steps = [compact_step] + kept_steps

        output_lines = [summary_text, "", f"Compressed {len(old_steps)} steps into 1 summary step; kept {len(kept_steps)} recent step(s)."]
        return SkillResult(success=True, output="\n".join(output_lines))
