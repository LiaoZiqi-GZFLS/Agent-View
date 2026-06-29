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
from agent_controller.memory.models import (
    AntiPattern,
    ExperienceRecallResult,
    ExperienceSkill,
    Trajectory,
)
from agent_controller.memory.its_retrieval import InformationTheoreticRetrieval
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


def info_theoretic_n(store: MemoryStore, task: str, limit: int) -> List[Trajectory]:
    """Rank trajectories by the bounded info-theoretic score, Jaccard fallback."""
    entries = store.load()
    if not entries:
        return []
    try:
        eng = InformationTheoreticRetrieval(scoring_method="source_mi")
        eng.fit([t.task for t in entries])
        scores = eng.score_all(task)
    except Exception:  # noqa: BLE001 - recall must never break the task
        return similarity_n(store, task, limit)
    scored = [(s, t) for s, t in zip(scores, entries) if s > 0.0]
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


def render_experience(result: ExperienceRecallResult) -> str:
    """Render a richer recall block: skills, trajectories, anti-patterns."""
    blocks = []

    if result.skills:
        skill_lines = ["## 可复用经验"]
        for skill in result.skills:
            skill_lines.append(f"**{skill.name}**")
            skill_lines.append(f"适用场景: {skill.when}")
            if skill.prerequisites:
                skill_lines.append(f"前置条件: {'；'.join(skill.prerequisites)}")
            skill_lines.append("步骤:")
            for i, step in enumerate(skill.steps, start=1):
                skill_lines.append(f"{i}. {step}")
        blocks.append("\n".join(skill_lines))

    for traj in result.trajectories:
        lines = [f"## 历史任务: {traj.task} — {'成功' if traj.success else '失败'}"]
        if traj.app:
            lines.append(f"# 窗口: {traj.app}")
        if traj.reflection:
            lines.append(f"经验: {traj.reflection}")
        for i, step in enumerate(traj.steps, start=1):
            lines.append(_step_line(i, step))
        blocks.append("\n".join(lines))

    if result.anti_patterns:
        anti_lines = ["## 避坑提示"]
        for ap in result.anti_patterns:
            anti_lines.append(f"- {ap.symptom}（原因: {ap.cause}；处理: {ap.workaround}）")
        blocks.append("\n".join(anti_lines))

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
    if name == "info_theoretic":
        return info_theoretic_n
    logger.warning("Unknown recall strategy %r; falling back to similarity", name)
    return similarity_n
