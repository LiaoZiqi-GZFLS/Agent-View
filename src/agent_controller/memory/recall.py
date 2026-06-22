"""Recall strategy + markup rendering for the recall tool.

v1 strategy ``recent_n``: return the newest N trajectories without semantic
ranking — the LLM reads the menu and self-selects what (if anything) to imitate.
Swap in a similarity/embedding strategy later with the same signature.
"""
from typing import List

from agent_controller.memory.models import Trajectory
from agent_controller.memory.store import MemoryStore


def recent_n(store: MemoryStore, task: str, limit: int) -> List[Trajectory]:
    # `task` is intentionally unused in v1 (LLM self-selects from the menu).
    return store.recent(limit)


def _step_line(i: int, step) -> str:
    parts = [f"{i}. {step.tool}"]
    if step.target is not None:
        parts.append(f"target={step.target!r}")
    if step.text is not None:
        parts.append(f"text={step.text!r}")
    if step.key is not None:
        parts.append(f"key={step.key!r}")
    if step.app_name is not None:
        parts.append(f"app={step.app_name!r}")
    parts.append(f"-> {step.outcome}")
    return "   " + " ".join(parts)


def render_markup(trajectories: List[Trajectory]) -> str:
    """Render trajectories as a readable block for the LLM to learn from."""
    blocks = []
    for traj in trajectories:
        lines = [f"## 历史任务: {traj.task}"]
        if traj.app:
            lines.append(f"# 窗口: {traj.app}")
        for i, step in enumerate(traj.steps, start=1):
            lines.append(_step_line(i, step))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
