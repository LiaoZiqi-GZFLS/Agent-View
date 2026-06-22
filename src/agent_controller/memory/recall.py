"""Recall strategy + markup rendering for the recall tool.

Provides pluggable recall strategies with the same signature
``(store, task, limit) -> List[Trajectory]``:

- ``recent_n``: v1 behavior, newest N trajectories without ranking.
- ``similarity_n``: v2 behavior, rank by character-bigram Jaccard similarity.

The active strategy is selected by ``get_recall_strategy`` from settings.
"""
import logging
from typing import Callable, List, Optional

from agent_controller.config import settings
from agent_controller.memory.models import Trajectory
from agent_controller.memory.similarity import task_similarity
from agent_controller.memory.store import MemoryStore

logger = logging.getLogger(__name__)


def recent_n(store: MemoryStore, task: str, limit: int) -> List[Trajectory]:
    # `task` is intentionally unused in recent_n (LLM self-selects from the menu).
    return store.recent(limit)


def similarity_n(store: MemoryStore, task: str, limit: int) -> List[Trajectory]:
    """Return trajectories ranked by task similarity, dropping zero-overlap noise."""
    entries = store.load()
    scored = []
    for traj in entries:
        try:
            score = task_similarity(task, traj.task)
        except Exception:  # noqa: BLE001 - skip one bad entry, keep recalling
            continue
        if score > 0.0:
            scored.append((score, traj))
    # Highest score first; ties broken by newest created_at first.
    # created_at is ISO-8601, so lexicographic descending equals newest-first.
    scored.sort(key=lambda item: (item[0], item[1].created_at), reverse=True)
    return [traj for _score, traj in scored[:limit]]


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


def get_recall_strategy(name: Optional[str] = None) -> Callable[..., List[Trajectory]]:
    """Return the configured recall strategy function.

    Unknown names fall back to ``similarity_n`` with a warning.
    This is intentional best-effort isolation: recall must never break the
    main task, unlike ``get_detector`` / ``get_ocr_engine`` which fail fast.
    """
    if name is None:
        name = settings.memory_recall_strategy
    if name == "recent":
        return recent_n
    if name == "similarity":
        return similarity_n
    logger.warning("Unknown recall strategy %r; falling back to similarity", name)
    return similarity_n
